use crate::{Frame, Track};
use anyhow::{Context, Result, ensure};
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_AAC, DecoderOptions},
    errors::Error,
    formats::FormatOptions,
    io::MediaSourceStream,
    probe::Hint,
};

pub fn decode(path: &Path) -> Result<(Track, u32)> {
    read_track(path).with_context(|| format!("Reading {}", path.display()))
}

fn read_track(path: &Path) -> Result<(Track, u32)> {
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }
    let stream = MediaSourceStream::new(Box::new(File::open(path)?), Default::default());
    let mut format = symphonia::default::get_probe()
        .format(
            &hint,
            stream,
            &FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &Default::default(),
        )?
        .format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.sample_rate.is_some())
        .or_else(|| format.default_track())
        .context("No audio track")?;
    let id = track.id;
    let params = track.codec_params.clone();
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    // Avoid repeatedly copying the decoded song. Limit the initial
    // reservation from untrusted container metadata to 128 MiB.
    let mut pcm = Vec::with_capacity(params.n_frames.unwrap_or(0).min(1 << 24) as usize);
    let mut rate = 0;
    loop {
        let packet = match format.next_packet() {
            Ok(p) if p.track_id() == id => p,
            Ok(_) => continue,
            Err(Error::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        let audio = decoder.decode(&packet)?;
        let spec = *audio.spec();
        let channels = spec.channels.count();
        ensure!(
            (1..=2).contains(&channels),
            "Expected mono or stereo, got {channels} channels"
        );
        ensure!(
            rate == 0 || rate == spec.rate,
            "Sample rate changed mid-stream"
        );
        rate = spec.rate;
        let mut buffer = SampleBuffer::<f32>::new(audio.capacity() as u64, spec);
        buffer.copy_interleaved_ref(audio);
        if channels == 2 {
            pcm.extend_from_slice(buffer.samples().as_chunks::<2>().0);
        } else {
            pcm.extend(buffer.samples().iter().map(|&v| [v, v]));
        }
    }
    ensure!(!pcm.is_empty(), "Empty audio");
    // Symphonia 0.5 decodes the AAC priming and final partial packet in
    // full. Respect a single normal-speed MP4 edit in media sample units.
    if params.codec == CODEC_TYPE_AAC
        && params
            .time_base
            .is_some_and(|tb| tb.numer == 1 && tb.denom == rate)
        && let Some(end) = params.n_frames
        && let Some(start) = aac_start(path, id)
        && start < end
        && end <= pcm.len() as u64
    {
        pcm.truncate(end as usize);
        pcm.drain(..start as usize);
    }
    Ok((pcm, rate))
}

fn aac_start(path: &Path, track: u32) -> Option<u64> {
    fn atom(
        file: &mut File,
        mut range: Range<u64>,
        name: &[u8; 4],
        mut index: u32,
    ) -> Option<Range<u64>> {
        while range.end.checked_sub(range.start)? >= 8 {
            file.seek(SeekFrom::Start(range.start)).ok()?;
            let mut head = [0; 8];
            file.read_exact(&mut head).ok()?;
            let (header, size) = match u32::from_be_bytes(head[..4].try_into().ok()?) {
                0 => (8, range.end - range.start),
                1 => {
                    let mut wide = [0; 8];
                    file.read_exact(&mut wide).ok()?;
                    (16, u64::from_be_bytes(wide))
                }
                n => (8, u64::from(n)),
            };
            if size < header || size > range.end - range.start {
                return None;
            }
            if &head[4..] == name {
                if index == 0 {
                    return Some(range.start + header..range.start + size);
                }
                index -= 1;
            }
            range.start += size;
        }
        None
    }
    let mut file = File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    let movie = atom(&mut file, 0..size, b"moov", 0)?;
    let track = atom(&mut file, movie, b"trak", track)?;
    let edits = atom(&mut file, track, b"edts", 0)?;
    let list = atom(&mut file, edits, b"elst", 0)?;
    let n = usize::try_from(list.end - list.start).ok()?;
    if !matches!(n, 20 | 28) {
        return None;
    }
    let mut data = [0; 28];
    file.read_exact(&mut data[..n]).ok()?;
    if data[4..8] != 1u32.to_be_bytes() || data[n - 4..n] != 65536u32.to_be_bytes() {
        return None;
    }
    match (data[0], n) {
        (0, 20) => u64::try_from(i32::from_be_bytes(data[12..16].try_into().ok()?)).ok(),
        (1, 28) => u64::try_from(i64::from_be_bytes(data[16..24].try_into().ok()?)).ok(),
        _ => None,
    }
}

pub fn start_wav(dir: &Path, count: usize, rate: u32) -> Result<tempfile::NamedTempFile> {
    ensure!(
        count < ((u32::MAX as usize - 128) / 8),
        "Track exceeds WAV size limit"
    );
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    // Same RIFF layout as stem_fission.audio.save_wav, including the
    // zero-length format extension and the fact chunk for IEEE float.
    let frames = count as u32;
    let bytes = frames * 8;
    let mut header = Vec::with_capacity(58);
    header.extend(b"RIFF");
    header.extend((50 + bytes).to_le_bytes());
    header.extend(b"WAVEfmt ");
    header.extend(18u32.to_le_bytes());
    header.extend(3u16.to_le_bytes());
    header.extend(2u16.to_le_bytes());
    header.extend(rate.to_le_bytes());
    header.extend(
        rate.checked_mul(8)
            .context("Invalid WAV rate")?
            .to_le_bytes(),
    );
    header.extend(8u16.to_le_bytes());
    header.extend(32u16.to_le_bytes());
    header.extend(0u16.to_le_bytes());
    header.extend(b"fact");
    header.extend(4u32.to_le_bytes());
    header.extend(frames.to_le_bytes());
    header.extend(b"data");
    header.extend(bytes.to_le_bytes());
    temp.write_all(&header)?;
    Ok(temp)
}

pub fn write_frames(temp: &mut tempfile::NamedTempFile, track: &[Frame]) -> Result<()> {
    #[cfg(target_endian = "little")]
    temp.write_all(bytemuck::cast_slice(track))?;
    #[cfg(target_endian = "big")]
    for sample in track.as_flattened() {
        temp.write_all(&sample.to_le_bytes())?;
    }
    Ok(())
}
