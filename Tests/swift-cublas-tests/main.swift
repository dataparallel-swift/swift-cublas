import CUDA
import CUBLAS
import Testing

// https://docs.nvidia.com/cuda/archive/12.2.2/cublas/index.html#example-code

func idx2c(_ i: Int, _ j: Int, _ ld: Int) -> Int {
    (j * ld) + i
}

func cuda_safe_call(file: StaticString = #file, line: UInt = #line, _ function: () -> CUresult) -> ()
{
    let result = function()
    guard CUDA_SUCCESS == result else {
        var name : UnsafePointer<CChar>? = nil
        var desc : UnsafePointer<CChar>? = nil
        cuGetErrorName(result, &name)
        cuGetErrorString(result, &desc)
        fatalError("CUDA call failed with error \(String.init(cString: name!)) (\(result.rawValue)): \(String.init(cString: desc!))", file: file, line: line)
    }
}

func cublas_safe_call(file: StaticString = #file, line: UInt = #line, _ function: () -> cublasStatus_t) -> ()
{
    let result = function()
    guard CUBLAS_STATUS_SUCCESS == result else {
        let name: UnsafePointer<CChar> = cublasGetStatusName(result)
        let desc: UnsafePointer<CChar> = cublasGetStatusString(result)
        fatalError("CUBLAS call failed with error \(String.init(cString: name)) (\(result.rawValue)): \(String.init(cString: desc))", file: file, line: line)
    }
}

func modify(_ handle: cublasHandle_t, _ m: UnsafeMutablePointer<Float>, _ ldm: Int, _ n: Int, _ p: Int, _ q: Int, _ alpha: Float, _ beta: Float) {
    var alpha_ = alpha
    var beta_ = beta
    cublas_safe_call { cublasSscal_v2(handle, Int32(n-q),   &alpha_, m + idx2c(p, q, ldm), Int32(ldm)) }
    cublas_safe_call { cublasSscal_v2(handle, Int32(ldm-p), &beta_,  m + idx2c(p, q, ldm), 1) }
}

@Test func example2() {
    let M: Int = 6
    let N: Int = 5
    var a = Array<Float>.init(
        unsafeUninitializedCapacity: M * N,
        initializingWith: { buffer, initializedCount in
            for j in 0..<N {
                for i in 0..<M {
                    buffer[idx2c(i, j, M)] = Float(i * N + j + 1)
                }
            }
            initializedCount = M * N
        })

    var dev: CUdevice = 0
    var ctx: CUcontext? = nil
    cuda_safe_call { cuInit(0) }
    cuda_safe_call { cuDeviceGet(&dev, 0) }
    cuda_safe_call { cuDevicePrimaryCtxRetain(&ctx, dev) }
    defer {
        cuda_safe_call { cuDevicePrimaryCtxRelease_v2(dev) }
    }

    var hdl: cublasHandle_t? = nil
    cublas_safe_call { cublasCreate_v2(&hdl) }
    defer {
        cublas_safe_call { cublasDestroy_v2(hdl) }
    }

    var devPtrA: CUdeviceptr = 0
    cuda_safe_call { cuMemAlloc_v2(&devPtrA, M * N * MemoryLayout<Float>.size) }
    defer {
        cuda_safe_call { cuMemFree_v2(devPtrA) }
    }

    // playing fast-and-loose with the interaction between the CUDA driver and
    // runtime APIs. This should be fine because we are initialising the default
    // context before calling any runtime API functions, so that is the context
    // that will be picked.
    a.withUnsafeBytes { hostPtrA in
        cublas_safe_call { cublasSetMatrix(Int32(M), Int32(N), Int32(MemoryLayout<Float>.size), hostPtrA.baseAddress, Int32(M), unsafeBitCast(devPtrA, to: UnsafeMutablePointer<Float>?.self), Int32(M)) }
    }

    modify(hdl!, unsafeBitCast(devPtrA, to: UnsafeMutablePointer<Float>?.self)!, M, N, 1, 2, 16.0, 12.0)

    a.withUnsafeMutableBytes { hostPtrA in
        cublas_safe_call { cublasGetMatrix(Int32(M), Int32(N), Int32(MemoryLayout<Float>.size), unsafeBitCast(devPtrA, to: UnsafeMutablePointer<Float>?.self), Int32(M), hostPtrA.baseAddress, Int32(M)) }
    }

    for j in 0..<N {
        for i in 0..<M {
            print(String(format: "%7.0f", a[idx2c(i,j,M)]))
        }
        print("")
    }
}

