use super::*;
use cudarc::cublaslt::{CudaBlasLT, Matmul, result as lt, sys::*};
use cudarc::driver::{DevicePtr, DevicePtrMut};
use std::{cell::RefCell, ffi::c_void};

// PyTorch 2.11 on Ada passes one MiB to cublasLtMatmulAlgoGetHeuristic.
// The 4 MiB default in cudarc changes split-K for the encoder and hence
// where partial sums get rounded to BF16.
const WORKSPACE: usize = 1 << 20;
// The float mel projection uses the regular cuBLAS default :4096:2:16:8.
const MEL_WORKSPACE: usize = (4096 * 2 + 16 * 8) * 1024;
pub(super) struct Blas {
    handle: cublasLtHandle_t,
    pref: cublasLtMatmulPreference_t,
    work: CudaSlice<u8>,
    plans: RefCell<Vec<Plan>>,
}

#[derive(Clone, Copy, PartialEq)]
struct Shape {
    ty: cudaDataType,
    n: usize,
    rows: usize,
    k: usize,
    m: usize,
    bias: bool,
}
struct Plan {
    shape: Shape,
    a: Layout,
    b: Layout,
    c: Layout,
    op: Op,
    algo: cublasLtMatmulAlgo_t,
    workspace: usize,
}
struct Layout(cublasLtMatrixLayout_t);
struct Op(cublasLtMatmulDesc_t);

impl Drop for Layout {
    fn drop(&mut self) {
        unsafe {
            let _ = lt::destroy_matrix_layout(self.0);
        }
    }
}
impl Drop for Op {
    fn drop(&mut self) {
        unsafe {
            let _ = lt::destroy_matmul_desc(self.0);
        }
    }
}
impl Drop for Blas {
    fn drop(&mut self) {
        self.plans.get_mut().clear();
        unsafe {
            let _ = lt::destroy_matmul_pref(self.pref);
            let _ = lt::destroy_handle(self.handle);
        }
    }
}

impl Layout {
    fn new(ty: cudaDataType, rows: usize, cols: usize) -> Result<Self> {
        Ok(Self(lt::create_matrix_layout(
            ty,
            rows as u64,
            cols as u64,
            rows as i64,
        )?))
    }
}
impl Op {
    fn set<T>(&self, attr: cublasLtMatmulDescAttributes_t, value: T) -> Result<()> {
        unsafe {
            lt::set_matmul_desc_attribute(
                self.0,
                attr,
                (&value as *const T).cast(),
                size_of::<T>(),
            )?;
        }
        Ok(())
    }
}

impl Blas {
    pub(super) fn preload() -> Result<()> {
        use cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        let handle = lt::create_handle()?;
        // One algorithm ID suffices to load each type's kernel table.
        // No matrices, workspace or heuristic choices are needed here.
        unsafe {
            for ty in [CUDA_R_32F, CUDA_R_16BF] {
                let mut id = 0;
                let mut count = 0;
                cublasLtMatmulAlgoGetIds(
                    handle,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    CUDA_R_32F,
                    ty,
                    ty,
                    ty,
                    ty,
                    1,
                    &mut id,
                    &mut count,
                );
            }
            lt::destroy_handle(handle)?;
        }
        Ok(())
    }

    pub fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let work = unsafe { stream.alloc(MEL_WORKSPACE)? };
        let handle = lt::create_handle()?;
        let pref = lt::create_matmul_pref().inspect_err(|_| unsafe {
            let _ = lt::destroy_handle(handle);
        })?;
        Ok(Self {
            handle,
            pref,
            work,
            plans: RefCell::default(),
        })
    }

    pub fn project<T: cudarc::driver::DeviceRepr>(
        &self,
        x: &impl DevicePtr<T>,
        weight: &CudaSlice<T>,
        bias: Option<&CudaSlice<T>>,
        [n, k]: [usize; 2],
        y: &mut impl DevicePtrMut<T>,
    ) -> Result<()>
    where
        CudaBlasLT: Matmul<T>,
    {
        use cublasLtMatmulDescAttributes_t::*;
        let m = weight.len() / k;
        let rows = x.len() / k;
        ensure!(
            weight.len() == m * k
                && rows <= n
                && x.len() == rows * k
                && y.len() == rows * m
                && bias.is_none_or(|b| b.len() == m),
            "Invalid linear layer shape"
        );
        let stream = self.work.stream();
        let (wp, _w) = weight.device_ptr(stream);
        let (xp, _x) = x.device_ptr(stream);
        let (yp, _y) = y.device_ptr_mut(stream);
        let (buf, _buf) = self.work.device_ptr(stream);
        let (bias, _bias) = bias.map(|v| v.device_ptr(stream)).unzip();
        let shape = Shape {
            ty: <CudaBlasLT as Matmul<T>>::matrix_type(),
            n,
            rows,
            m,
            k,
            bias: bias.is_some(),
        };
        // The layout and the selected reduction depend on shape, but
        // successive layers of equal width have different bias pointers.
        let mut plans = self.plans.borrow_mut();
        let plan = if let Some(plan) = plans.iter().find(|p| p.shape == shape) {
            if let Some(ptr) = bias {
                plan.op.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, ptr)?;
            }
            plan
        } else {
            let plan = self.plan(shape, bias)?;
            if plans.len() == 64 {
                plans.remove(0);
            }
            plans.push(plan);
            plans.last().unwrap()
        };
        // All operands are aligned CUDA allocations on this one private
        // stream. W^T X is the column-major view of the desired X W^T.
        unsafe {
            lt::matmul(
                self.handle,
                plan.op.0,
                (&1f32 as *const f32).cast(),
                (&0f32 as *const f32).cast(),
                wp as *const c_void,
                plan.a.0,
                xp as *const c_void,
                plan.b.0,
                yp as *const c_void,
                plan.c.0,
                yp as *mut c_void,
                plan.c.0,
                &plan.algo,
                buf as *mut c_void,
                plan.workspace,
                stream.cu_stream().cast(),
            )?;
        }
        Ok(())
    }

    fn plan(&self, shape: Shape, bias: Option<u64>) -> Result<Plan> {
        use cublasLtMatmulDescAttributes_t::*;
        let Shape {
            ty, n, rows, k, m, ..
        } = shape;
        // PyTorch presents both operands transposed for the float
        // spectrogram product, compared with the BF16 linear layers.
        let mel = ty == cudaDataType::CUDA_R_32F;
        let (a, b, transpose, workspace) = if mel {
            (
                Layout::new(ty, m, k)?,
                Layout::new(ty, n, k)?,
                CUBLASLT_MATMUL_DESC_TRANSB,
                MEL_WORKSPACE,
            )
        } else {
            (
                Layout::new(ty, k, m)?,
                Layout::new(ty, k, n)?,
                CUBLASLT_MATMUL_DESC_TRANSA,
                WORKSPACE,
            )
        };
        let c = Layout::new(ty, m, n)?;
        let op = Op(lt::create_matmul_desc(
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cudaDataType::CUDA_R_32F,
        )?);
        op.set(transpose, 1i32)?; // CUBLAS_OP_T
        if let Some(ptr) = bias {
            op.set(
                CUBLASLT_MATMUL_DESC_EPILOGUE,
                cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS,
            )?;
            op.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, ptr)?;
        }
        unsafe {
            lt::set_matmul_pref_attribute(
                self.pref,
                cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&workspace as *const usize).cast(),
                size_of::<usize>(),
            )?;
            let plan =
                lt::get_matmul_algo_heuristic(self.handle, op.0, a.0, b.0, c.0, c.0, self.pref)?;
            // The algorithm is selected for the entire [n, k] projection.
            // The spectral and feed-forward tiles retain that reduction order.
            let (b, c) = if rows == n {
                (b, c)
            } else {
                ensure!(!mel, "Mel projection must use the full matrix");
                (Layout::new(ty, k, rows)?, Layout::new(ty, m, rows)?)
            };
            Ok(Plan {
                shape,
                a,
                b,
                c,
                op,
                algo: plan.algo,
                workspace,
            })
        }
    }
}
