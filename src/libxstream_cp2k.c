/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxstream/libxstream_cp2k.h>
#include <libxstream/libxstream_opencl.h>

/* reports the failing code regardless of verbosity, e.g., event waits do not record it */
#define OFFLOAD_EXPECT(RESULT, NAME) \
    do { \
      const int offload_expect_result_ = (RESULT); \
      if (EXIT_SUCCESS != offload_expect_result_) { \
        fprintf(stderr, "ERROR ACC/OpenCL: %s: %s (code=%i)\n", NAME, \
          libxstream_opencl_strerror(offload_expect_result_), offload_expect_result_); \
        abort(); \
      } \
    } while (0)


LIBXSTREAM_API const char* offloadGetErrorName(offloadError_t error)
{
  return libxstream_opencl_strerror(error);
}


LIBXSTREAM_API offloadError_t offloadGetLastError(void)
{
  return libxstream_opencl_error_consume();
}


LIBXSTREAM_API void offloadMemsetAsync(void* ptr, int val, size_t size, offloadStream_t stream)
{
  const int result = libxstream_opencl_memset(ptr, val, 0 /*offset*/, size, (libxstream_stream_t*)stream);
  OFFLOAD_EXPECT(result, "offloadMemsetAsync");
}


LIBXSTREAM_API void offloadMemset(void* ptr, int val, size_t size)
{
  offloadMemsetAsync(ptr, val, size, NULL);
}


LIBXSTREAM_API void offloadMemcpyAsyncHtoD(void* ptr_dev, const void* ptr_hst, size_t size, offloadStream_t stream)
{
  const int result = libxstream_mem_copy_h2d(ptr_hst, ptr_dev, size, (libxstream_stream_t*)stream);
  OFFLOAD_EXPECT(result, "offloadMemcpyAsyncHtoD");
}


LIBXSTREAM_API void offloadMemcpyAsyncDtoH(void* ptr_hst, const void* ptr_dev, size_t size, offloadStream_t stream)
{
  const int result = libxstream_mem_copy_d2h(ptr_dev, ptr_hst, size, (libxstream_stream_t*)stream);
  OFFLOAD_EXPECT(result, "offloadMemcpyAsyncDtoH");
}


LIBXSTREAM_API void offloadMemcpyAsyncDtoD(void* dst, const void* src, size_t size, offloadStream_t stream)
{
  const int result = libxstream_mem_copy_d2d(src, dst, size, (libxstream_stream_t*)stream);
  OFFLOAD_EXPECT(result, "offloadMemcpyAsyncDtoD");
}


LIBXSTREAM_API void offloadMemcpyHtoD(void* ptr_dev, const void* ptr_hst, size_t size)
{
  offloadMemcpyAsyncHtoD(ptr_dev, ptr_hst, size, NULL);
}


LIBXSTREAM_API void offloadMemcpyDtoH(void* ptr_hst, const void* ptr_dev, size_t size)
{
  offloadMemcpyAsyncDtoH(ptr_hst, ptr_dev, size, NULL);
}


LIBXSTREAM_API void offloadMemcpyToSymbol(const void* symbol, const void* src, size_t count)
{
  LIBXS_UNUSED(symbol);
  LIBXS_UNUSED(src);
  LIBXS_UNUSED(count);
  LIBXS_ASSERT(NULL == symbol || NULL == src || 0 == count);
}


LIBXSTREAM_API void offloadEventCreate(offloadEvent_t* event)
{
  const int result = libxstream_event_create((libxstream_event_t**)event);
  OFFLOAD_EXPECT(result, "offloadEventCreate");
}


LIBXSTREAM_API void offloadEventDestroy(offloadEvent_t event)
{
  const int result = libxstream_event_destroy((libxstream_event_t*)event);
  OFFLOAD_EXPECT(result, "offloadEventDestroy");
}


LIBXSTREAM_API void offloadEventSynchronize(offloadEvent_t event)
{
  const int result = libxstream_event_sync((libxstream_event_t*)event);
  OFFLOAD_EXPECT(result, "offloadEventSynchronize");
}


LIBXSTREAM_API void offloadEventRecord(offloadEvent_t event, offloadStream_t stream)
{
  const int result = libxstream_event_record((libxstream_event_t*)event, (libxstream_stream_t*)stream);
  OFFLOAD_EXPECT(result, "offloadEventRecord");
}


LIBXSTREAM_API bool offloadEventQuery(offloadEvent_t event)
{
  libxstream_bool_t has_occurred = 0;
  const int result = libxstream_event_query((libxstream_event_t*)event, &has_occurred);
  OFFLOAD_EXPECT(result, "offloadEventQuery");
  return 0 != has_occurred;
}


LIBXSTREAM_API void offloadStreamCreate(offloadStream_t* stream)
{
  const int result = libxstream_stream_create((libxstream_stream_t**)stream, "Offload Stream", LIBXSTREAM_STREAM_DEFAULT);
  OFFLOAD_EXPECT(result, "offloadStreamCreate");
}


LIBXSTREAM_API void offloadStreamDestroy(offloadStream_t stream)
{
  const int result = libxstream_stream_destroy((libxstream_stream_t*)stream);
  OFFLOAD_EXPECT(result, "offloadStreamDestroy");
}


LIBXSTREAM_API void offloadStreamSynchronize(offloadStream_t stream)
{
  const int result = libxstream_stream_sync((libxstream_stream_t*)stream);
  OFFLOAD_EXPECT(result, "offloadStreamSynchronize");
}


LIBXSTREAM_API void offloadStreamWaitEvent(offloadStream_t stream, offloadEvent_t event)
{
  const int result = libxstream_stream_wait_event((libxstream_stream_t*)stream, (libxstream_event_t*)event);
  OFFLOAD_EXPECT(result, "offloadStreamWaitEvent");
}


LIBXSTREAM_API void offloadMallocHost(void** ptr, size_t size)
{
  const int result = libxstream_mem_host_allocate(ptr, size, NULL);
  OFFLOAD_EXPECT(result, "offloadMallocHost");
}


LIBXSTREAM_API bool offloadHostMemoryDeviceAccessible(void)
{
  return 0 != libxstream_mem_host_device_accessible();
}


LIBXSTREAM_API void offloadMalloc(void** ptr, size_t size)
{
  const int result = libxstream_mem_allocate(ptr, size);
  OFFLOAD_EXPECT(result, "offloadMalloc");
}


LIBXSTREAM_API void offloadFree(void* ptr)
{
  const int result = libxstream_mem_deallocate(ptr);
  OFFLOAD_EXPECT(result, "offloadFree");
}


LIBXSTREAM_API void offloadFreeHost(void* ptr)
{
  const int result = libxstream_mem_host_deallocate(ptr, NULL);
  OFFLOAD_EXPECT(result, "offloadFreeHost");
}


LIBXSTREAM_API void offloadDeviceSynchronize(void)
{
  const int result = libxstream_device_sync();
  OFFLOAD_EXPECT(result, "offloadDeviceSynchronize");
}


LIBXSTREAM_API void offloadEnsureMallocHeapSize(size_t required_size)
{ /* OpenCL has no device-side malloc heap: nothing to reserve (CP2K's grid library asks for 64 MiB) */
  LIBXS_UNUSED(required_size);
}
