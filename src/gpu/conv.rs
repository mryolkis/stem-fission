//! Same cuDNN forward graph and instantaneous heuristic used by PyTorch.
//! The legacy implicit GEMM API chooses a different reduction for short FIRs.
use super::Gpu;
use anyhow::{Context, Result, ensure};
use cudarc::{
    cudnn::{
        CudnnDataType, result,
        sys::{
            cudnnBackendAttributeName_t::*, cudnnBackendAttributeType_t::*,
            cudnnBackendDescriptorType_t::*, cudnnBackendHeurMode_t::*, *,
        },
    },
    driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr},
};
use std::{
    cell::{RefCell, RefMut},
    ffi::c_void,
    ptr,
};

const IDS: [i64; 3] = [120, 119, 121]; // x, w, y

#[derive(Clone, Copy, PartialEq)]
struct Conv {
    ty: cudnnDataType_t,
    x: [usize; 4],
    w: [usize; 4],
    y: [usize; 4],
    stride: [usize; 2],
    pad: usize,
}

pub(super) struct Dnn {
    handle: cudnnHandle_t,
    plans: RefCell<Vec<Plan>>,
}

struct Plan {
    key: Conv,
    descriptor: Desc,
    workspace: usize,
    engine: i64,
}

impl Dnn {
    pub(super) fn preload(stream: &CudaStream) -> Result<()> {
        // Full 44.1 -> 24 kHz window used by the audio encoder.
        use super::WINDOW;
        Self::new(stream)?.plan(Conv {
            ty: cudnnDataType_t::CUDNN_DATA_FLOAT,
            x: [1, 1, 1, WINDOW + 171],
            w: [80, 1, 1, 171],
            y: [1, 80, 1, WINDOW / 147 + 1],
            stride: [1, 147],
            pad: 0,
        })?;
        Ok(())
    }

    pub fn new(stream: &CudaStream) -> Result<Self> {
        let dnn = Self {
            handle: result::create_handle()?,
            plans: RefCell::default(),
        };
        unsafe {
            result::set_stream(dnn.handle, stream.cu_stream().cast())?;
        }
        Ok(dnn)
    }
}

impl Drop for Dnn {
    fn drop(&mut self) {
        self.plans.get_mut().clear();
        unsafe {
            let _ = result::destroy_handle(self.handle);
        }
    }
}

// The cuDNN query for engine configs writes into an array of existing
// descriptor handles. Keep exactly the layout of cudnnBackendDescriptor_t.
#[repr(transparent)]
struct Desc(cudnnBackendDescriptor_t);

impl Drop for Desc {
    fn drop(&mut self) {
        unsafe {
            cudnnBackendDestroyDescriptor(self.0);
        }
    }
}

impl Desc {
    fn new(kind: cudnnBackendDescriptorType_t) -> Result<Self> {
        let mut d = ptr::null_mut();
        unsafe {
            cudnnBackendCreateDescriptor(kind, &mut d).result()?;
        }
        Ok(Self(d))
    }

    // The attribute type determines the element layout. Keep the untyped
    // API private to the descriptor builders below.
    fn set<T>(
        &self,
        name: cudnnBackendAttributeName_t,
        ty: cudnnBackendAttributeType_t,
        data: &[T],
    ) -> Result<()> {
        unsafe {
            cudnnBackendSetAttribute(self.0, name, ty, data.len() as i64, data.as_ptr().cast())
                .result()
        }
        .with_context(|| format!("cuDNN setting {name:?}"))
    }

    fn get<T>(
        &self,
        name: cudnnBackendAttributeName_t,
        ty: cudnnBackendAttributeType_t,
        data: &mut [T],
    ) -> Result<usize> {
        let mut n = 0;
        let dst = if data.is_empty() {
            ptr::null_mut()
        } else {
            data.as_mut_ptr().cast()
        };
        unsafe {
            cudnnBackendGetAttribute(self.0, name, ty, data.len() as i64, &mut n, dst).result()
        }
        .with_context(|| format!("cuDNN reading {name:?}"))?;
        Ok(n as usize)
    }

    fn finish(self) -> Result<Self> {
        unsafe {
            cudnnBackendFinalize(self.0).result()?;
        }
        Ok(self)
    }

    fn tensor(shape: [usize; 4], id: i64, ty: cudnnDataType_t) -> Result<Self> {
        let dims = shape.map(|v| v as i64);
        let [_, c, h, w] = dims;
        let strides = [c * h * w, h * w, w, 1];
        let t = Self::new(CUDNN_BACKEND_TENSOR_DESCRIPTOR)?;
        t.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &[ty])?;
        t.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, &dims)?;
        t.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, &strides)?;
        t.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &[id])?;
        t.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &[32i64])?;
        t.finish()
    }

    fn plan(&self, handle: cudnnHandle_t) -> Result<(Self, i64)> {
        let heur = Self::new(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR)?;
        heur.set(
            CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,
            CUDNN_TYPE_BACKEND_DESCRIPTOR,
            &[self.0],
        )?;
        heur.set(
            CUDNN_ATTR_ENGINEHEUR_MODE,
            CUDNN_TYPE_HEUR_MODE,
            &[CUDNN_HEUR_MODE_INSTANT],
        )?;
        let heur = heur.finish()?;
        let n = heur.get::<Desc>(
            CUDNN_ATTR_ENGINEHEUR_RESULTS,
            CUDNN_TYPE_BACKEND_DESCRIPTOR,
            &mut [],
        )?;
        let mut configs = (0..n)
            .map(|_| Self::new(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR))
            .collect::<Result<Vec<_>>>()?;
        let count = heur.get(
            CUDNN_ATTR_ENGINEHEUR_RESULTS,
            CUDNN_TYPE_BACKEND_DESCRIPTOR,
            &mut configs,
        )?;
        for config in configs.iter().take(count) {
            let mut engine = Self::new(CUDNN_BACKEND_ENGINE_DESCRIPTOR)?;
            config.get(
                CUDNN_ATTR_ENGINECFG_ENGINE,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                std::slice::from_mut(&mut engine),
            )?;
            let mut notes = [0i32; 16];
            let count = engine.get(
                CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                CUDNN_TYPE_NUMERICAL_NOTE,
                &mut notes,
            )?;
            if notes[..count].contains(
                &(cudnnBackendNumericalNote_t::CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS as i32),
            ) {
                continue;
            }
            let plan = Self::new(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR)?;
            plan.set(
                CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                CUDNN_TYPE_HANDLE,
                &[handle],
            )?;
            plan.set(
                CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                &[config.0],
            )?;
            if let Ok(plan) = plan.finish() {
                let mut id = [-1i64];
                // An unavailable engine ID only disables streaming resampling.
                if !matches!(
                    engine.get(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, &mut id),
                    Ok(1)
                ) {
                    id[0] = -1;
                }
                return Ok((plan, id[0]));
            }
        }
        anyhow::bail!("cuDNN found no supported forward convolution")
    }
}

impl Dnn {
    fn plan(&self, key: Conv) -> Result<Plan> {
        // The waveform and patch embedding use contiguous NCHW tensors.
        let xt = Desc::tensor(key.x, IDS[0], key.ty)?;
        let wt = Desc::tensor(key.w, IDS[1], key.ty)?;
        let yt = Desc::tensor(key.y, IDS[2], key.ty)?;
        let conv = Desc::new(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR)?;
        conv.set(
            CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
            CUDNN_TYPE_DATA_TYPE,
            &[cudnnDataType_t::CUDNN_DATA_FLOAT],
        )?;
        conv.set(
            CUDNN_ATTR_CONVOLUTION_CONV_MODE,
            CUDNN_TYPE_CONVOLUTION_MODE,
            &[cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION],
        )?;
        conv.set(
            CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,
            CUDNN_TYPE_INT64,
            &[2i64],
        )?;
        conv.set(
            CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
            CUDNN_TYPE_INT64,
            &[key.pad as i64; 2],
        )?;
        conv.set(
            CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
            CUDNN_TYPE_INT64,
            &[key.pad as i64; 2],
        )?;
        conv.set(
            CUDNN_ATTR_CONVOLUTION_DILATIONS,
            CUDNN_TYPE_INT64,
            &[1i64; 2],
        )?;
        conv.set(
            CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
            CUDNN_TYPE_INT64,
            &key.stride.map(|v| v as i64),
        )?;
        let conv = conv.finish()?;
        let op = Desc::new(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR)?;
        for (attr, d) in [
            (CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, &xt),
            (CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, &wt),
            (CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, &yt),
            (CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, &conv),
        ] {
            op.set(attr, CUDNN_TYPE_BACKEND_DESCRIPTOR, &[d.0])?;
        }
        op.set(
            CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
            CUDNN_TYPE_FLOAT,
            &[1f32],
        )?;
        op.set(
            CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,
            CUDNN_TYPE_FLOAT,
            &[0f32],
        )?;
        let op = op.finish()?;
        let graph = Desc::new(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR)?;
        graph.set(
            CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
            CUDNN_TYPE_HANDLE,
            &[self.handle],
        )?;
        graph.set(
            CUDNN_ATTR_OPERATIONGRAPH_OPS,
            CUDNN_TYPE_BACKEND_DESCRIPTOR,
            &[op.0],
        )?;
        let graph = graph.finish()?;
        let (descriptor, engine) = graph.plan(self.handle)?;
        let mut size = [0i64];
        descriptor.get(
            CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
            CUDNN_TYPE_INT64,
            &mut size,
        )?;
        Ok(Plan {
            key,
            descriptor,
            workspace: size[0].max(1) as usize,
            engine,
        })
    }

    // Bound the cache even when a long-lived handle sees many different
    // rates and lengths. A split must check the same plan it will execute.
    fn cached(&self, key: Conv) -> Result<RefMut<'_, Plan>> {
        let mut plans = self.plans.borrow_mut();
        let index = if let Some(i) = plans.iter().position(|p| p.key == key) {
            i
        } else {
            let entry = self.plan(key)?;
            if plans.len() == 16 {
                plans.remove(0);
            }
            plans.push(entry);
            plans.len() - 1
        };
        Ok(RefMut::map(plans, |plans| &mut plans[index]))
    }

    // On the pinned Ada runtime, engine 28 accumulates these stereo FIRs
    // with one FP32 FMA per tap, in increasing order. Engines 48 and 53
    // can give different bits even for the same filter coefficients.
    pub(super) fn fir_engine(
        &self,
        frames: usize,
        src: usize,
        dst: usize,
        width: usize,
    ) -> Option<i64> {
        let taps = src + 2 * width;
        self.cached(Conv {
            ty: cudnnDataType_t::CUDNN_DATA_FLOAT,
            x: [2, 1, 1, frames + taps],
            w: [dst, 1, 1, taps],
            y: [2, dst, 1, frames / src + 1],
            stride: [1, src],
            pad: 0,
        })
        .ok()
        .map(|plan| plan.engine)
    }
}

impl Gpu {
    pub(super) fn convolution<T: DeviceRepr + CudnnDataType>(
        &self,
        x: &CudaSlice<T>,
        w: &CudaSlice<T>,
        shape: [usize; 4],
        kernel: [usize; 2],
        stride: [usize; 2],
        pad: usize,
    ) -> Result<CudaSlice<T>> {
        let [n, ci, h, width] = shape;
        let [kh, kw] = kernel;
        let co = w.len() / (ci * kh * kw);
        ensure!(
            x.len() == n * ci * h * width && w.len() == co * ci * kh * kw,
            "Inconsistent convolution shape"
        );
        let oh = (h + 2 * pad - kh) / stride[0] + 1;
        let ow = (width + 2 * pad - kw) / stride[1] + 1;
        let len = n * co * oh * ow;
        ensure!(
            len.max(x.len()).max(w.len()) <= i32::MAX as usize,
            "Convolution tensor is too large"
        );

        let key = Conv {
            ty: T::DATA_TYPE,
            x: shape,
            w: [co, ci, kh, kw],
            y: [n, co, oh, ow],
            stride,
            pad,
        };
        let plan = self.dnn.cached(key)?;
        // beta=0 writes every output. Inputs, output and scratch are
        // whole CUDA allocations on this handle's single private stream.
        let mut y = unsafe { self.stream.alloc::<T>(len)? };
        let mut work = unsafe { self.stream.alloc::<u8>(plan.workspace)? };
        {
            let (xp, _x) = x.device_ptr(&self.stream);
            let (wp, _w) = w.device_ptr(&self.stream);
            let (yp, _y) = y.device_ptr_mut(&self.stream);
            let (buf, _buf) = work.device_ptr_mut(&self.stream);
            let args = Desc::new(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR)?;
            args.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, &IDS)?;
            args.set(
                CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                CUDNN_TYPE_VOID_PTR,
                &[xp as *mut c_void, wp as *mut c_void, yp as *mut c_void],
            )?;
            args.set(
                CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                CUDNN_TYPE_VOID_PTR,
                &[buf as *mut c_void],
            )?;
            let args = args.finish()?;
            unsafe {
                cudnnBackendExecute(self.dnn.handle, plan.descriptor.0, args.0).result()?;
            }
        }
        Ok(y)
    }
}
