// Copyright (c) 2025 The swift-cublas authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import CUBLAS
import CUDA
import Testing

// https://docs.nvidia.com/cuda/archive/12.2.2/cublas/index.html#example-code

func idx2c(_ i: Int, _ j: Int, _ ld: Int) -> Int {
    (j * ld) + i
}

func cuda_safe_call(file: StaticString = #file, line: UInt = #line, _ function: () -> CUresult) {
    let result = function()
    guard CUDA_SUCCESS == result else {
        var name: UnsafePointer<CChar>?
        var desc: UnsafePointer<CChar>?
        cuGetErrorName(result, &name)
        cuGetErrorString(result, &desc)
        // The only reasonable thing to do at this point is to crash the program
        // swiftlint:disable:next no_fatalerror
        fatalError(
            // This is a static C string, it is guaranteed to be non-null
            // swiftlint:disable:next force_unwrapping
            "CUDA call failed with error \(String(cString: name!)) (\(result.rawValue)): \(String(cString: desc!))",
            file: file,
            line: line
        )
    }
}

func cublas_safe_call(file: StaticString = #file, line: UInt = #line, _ function: () -> cublasStatus_t) {
    let result = function()
    guard CUBLAS_STATUS_SUCCESS == result else {
        let name: UnsafePointer<CChar> = cublasGetStatusName(result)
        let desc: UnsafePointer<CChar> = cublasGetStatusString(result)
        // swiftlint:disable:next no_fatalerror
        fatalError(
            "CUBLAS call failed with error \(String(cString: name)) (\(result.rawValue)): \(String(cString: desc))",
            file: file,
            line: line
        )
    }
}

func modify(
    _ handle: cublasHandle_t,
    _ m: UnsafeMutablePointer<Float>,
    _ ldm: Int,
    _ n: Int,
    _ p: Int,
    _ q: Int,
    _ alpha: Float,
    _ beta: Float
) {
    var alpha_ = alpha
    var beta_ = beta
    cublas_safe_call { cublasSscal_v2(handle, Int32(n - q), &alpha_, m + idx2c(p, q, ldm), Int32(ldm)) }
    cublas_safe_call { cublasSscal_v2(handle, Int32(ldm - p), &beta_, m + idx2c(p, q, ldm), 1) }
}

// swiftlint:disable:next function_body_length
@Test func example2() {
    let M = 6
    let N = 5
    var a = Array<Float>(
        unsafeUninitializedCapacity: M * N,
        initializingWith: { buffer, initializedCount in
            for j in 0 ..< N {
                for i in 0 ..< M {
                    buffer[idx2c(i, j, M)] = Float(i * N + j + 1)
                }
            }
            initializedCount = M * N
        }
    )

    var dev: CUdevice = 0
    var ctx: CUcontext?
    cuda_safe_call { cuInit(0) }
    cuda_safe_call { cuDeviceGet(&dev, 0) }
    cuda_safe_call { cuDevicePrimaryCtxRetain(&ctx, dev) }
    defer {
        cuda_safe_call { cuDevicePrimaryCtxRelease_v2(dev) }
    }

    var hdl: cublasHandle_t?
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
        cublas_safe_call { cublasSetMatrix(
            Int32(M),
            Int32(N),
            Int32(MemoryLayout<Float>.size),
            hostPtrA.baseAddress,
            Int32(M),
            unsafeBitCast(devPtrA, to: UnsafeMutablePointer<Float>?.self),
            Int32(M)
        ) }
    }

    // We have already failed if these pointers are non-null
    // swiftlint:disable:next force_unwrapping
    modify(hdl!, unsafeBitCast(devPtrA, to: UnsafeMutablePointer<Float>?.self)!, M, N, 1, 2, 16.0, 12.0)

    a.withUnsafeMutableBytes { hostPtrA in
        cublas_safe_call { cublasGetMatrix(
            Int32(M),
            Int32(N),
            Int32(MemoryLayout<Float>.size),
            unsafeBitCast(devPtrA, to: UnsafeMutablePointer<Float>?.self),
            Int32(M),
            hostPtrA.baseAddress,
            Int32(M)
        ) }
    }

    // for j in 0 ..< N {
    //     for i in 0 ..< M {
    //         print(String(format: "%7.0f", a[idx2c(i, j, M)]), terminator: "")
    //     }
    //     print("")
    // }

    // swiftformat:disable wrap consecutiveSpaces
    // swiftlint:disable comma
    let expected: Array<Float> = [
        1,    6,  11,  16,  21,  26,
        2,    7,  12,  17,  22,  27,
        3, 1536, 156, 216, 276, 336,
        4,  144,  14,  19,  24,  29,
        5,  160,  15,  20,  25,  30,
    ]
    // swiftlint:enable comma
    // swiftformat:enable all
    #expect(a == expected)
}
