// Hardware-accelerated Windows Media Foundation H.264 MP4 encoder for HRenderNew.
// Supports streaming raw BGRA8 (width * height * 4 bytes/frame) from stdin ("-") or a binary file.
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#include <codecapi.h>
#include <wrl/client.h>
#include <fcntl.h>
#include <io.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cwchar>
#include <vector>

#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "ole32.lib")

using Microsoft::WRL::ComPtr;

namespace
{
void checkHr(HRESULT hr, const char* step)
{
    if (FAILED(hr))
    {
        std::fprintf(stderr, "HRenderEncodeMp4 error at %s: 0x%08X\n", step, unsigned(hr));
        std::exit(1);
    }
}

size_t readExact(FILE* fp, uint8_t* dst, size_t totalBytes)
{
    size_t got = 0;
    while (got < totalBytes)
    {
        const size_t n = std::fread(dst + got, 1, totalBytes - got, fp);
        if (n == 0)
            break;
        got += n;
    }
    return got;
}

int decodeMp4ToRawBgra(const wchar_t* inPath, UINT32 reqW, UINT32 reqH, const wchar_t* outRawPath)
{
    const bool useStdout = (std::wcscmp(outRawPath, L"-") == 0);
    FILE* outFp = nullptr;
    if (useStdout)
    {
        _setmode(_fileno(stdout), _O_BINARY);
        outFp = stdout;
    }
    else
    {
        outFp = _wfopen(outRawPath, L"wb");
        if (!outFp)
        {
            std::fprintf(stderr, "HRenderEncodeMp4 --decode: failed to open output '%ls'.\n", outRawPath);
            return 1;
        }
    }
    std::setvbuf(outFp, nullptr, _IOFBF, 16 * 1024 * 1024);

    checkHr(CoInitializeEx(nullptr, COINIT_MULTITHREADED), "CoInitializeEx");
    checkHr(MFStartup(MF_VERSION), "MFStartup");
    {
        ComPtr<IMFAttributes> attrs;
        checkHr(MFCreateAttributes(&attrs, 3), "MFCreateAttributes");
        checkHr(attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE), "EnableHardwareTransforms");
        checkHr(attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE), "EnableVideoProcessing");

        ComPtr<IMFSourceReader> reader;
        checkHr(MFCreateSourceReaderFromURL(inPath, attrs.Get(), &reader), "MFCreateSourceReaderFromURL");

        ComPtr<IMFMediaType> mediaType;
        checkHr(MFCreateMediaType(&mediaType), "MFCreateMediaType decode");
        checkHr(mediaType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video), "Decode Major");
        checkHr(mediaType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32), "Decode Subtype RGB32");
        checkHr(reader->SetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, mediaType.Get()), "SetCurrentMediaType");

        ComPtr<IMFMediaType> actualType;
        checkHr(reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, &actualType), "GetCurrentMediaType");
        UINT32 w = 0, h = 0;
        checkHr(MFGetAttributeSize(actualType.Get(), MF_MT_FRAME_SIZE, &w, &h), "GetFrameSize");
        if ((reqW > 0 && w != reqW) || (reqH > 0 && h != reqH))
        {
            std::fprintf(stderr, "HRenderEncodeMp4 --decode: size mismatch (%ux%u vs expected %ux%u)\n", w, h, reqW, reqH);
            return 1;
        }
        LONG defaultStride = LONG(w * 4u);
        UINT32 strideAttr = 0;
        if (SUCCEEDED(actualType->GetUINT32(MF_MT_DEFAULT_STRIDE, &strideAttr)))
            defaultStride = LONG(int32_t(strideAttr));

        const size_t rowBytes = size_t(w) * 4u;
        while (true)
        {
            DWORD streamFlags = 0;
            ComPtr<IMFSample> sample;
            checkHr(reader->ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, &streamFlags, nullptr, &sample), "ReadSample");
            if (streamFlags & MF_SOURCE_READERF_ENDOFSTREAM)
                break;
            if (!sample)
                continue;

            ComPtr<IMFMediaBuffer> buf;
            checkHr(sample->ConvertToContiguousBuffer(&buf), "ConvertToContiguousBuffer");
            ComPtr<IMF2DBuffer> buf2d;
            BYTE* scan0 = nullptr;
            LONG pitch = defaultStride;
            if (SUCCEEDED(buf.As(&buf2d)))
            {
                checkHr(buf2d->Lock2D(&scan0, &pitch), "Lock2D");
                for (UINT32 y = 0; y < h; ++y)
                {
                    const BYTE* row = scan0 + LONG(y) * pitch;
                    std::fwrite(row, 1, rowBytes, outFp);
                }
                checkHr(buf2d->Unlock2D(), "Unlock2D");
            }
            else
            {
                DWORD curLen = 0;
                BYTE* raw = nullptr;
                checkHr(buf->Lock(&raw, nullptr, &curLen), "Lock");
                if (defaultStride < 0)
                {
                    const size_t absP = size_t(-defaultStride);
                    for (UINT32 y = 0; y < h; ++y)
                        std::fwrite(raw + size_t(h - 1u - y) * absP, 1, rowBytes, outFp);
                }
                else
                {
                    const size_t absP = size_t(defaultStride);
                    for (UINT32 y = 0; y < h; ++y)
                        std::fwrite(raw + size_t(y) * absP, 1, rowBytes, outFp);
                }
                checkHr(buf->Unlock(), "Unlock");
            }
        }
        std::fflush(outFp);
    }
    if (!useStdout && outFp)
        std::fclose(outFp);
    MFShutdown();
    CoUninitialize();
    return 0;
}
} // namespace

int wmain(int argc, wchar_t** argv)
{
    if (argc >= 6 && std::wcscmp(argv[1], L"--decode") == 0)
    {
        return decodeMp4ToRawBgra(argv[2], UINT32(_wtoi(argv[3])), UINT32(_wtoi(argv[4])), argv[5]);
    }
    if (argc < 6)
    {
        std::fprintf(stderr, "Usage: HRenderEncodeMp4.exe <out.mp4> <width> <height> <fps> <raw_bgra_file_or_-> [bitrate_mbps]\n");
        return 1;
    }
    const wchar_t* outPath = argv[1];
    const UINT32 width = UINT32(_wtoi(argv[2]));
    const UINT32 height = UINT32(_wtoi(argv[3]));
    const UINT32 fps = UINT32(_wtoi(argv[4]));
    const wchar_t* rawPath = argv[5];
    const UINT32 bitrateMbps = (argc >= 7 && _wtoi(argv[6]) > 0) ? UINT32(_wtoi(argv[6])) : 24u;

    const bool useStdin = ( std::wcscmp(rawPath, L"-") == 0 );
    FILE* fp = nullptr;
    if (useStdin)
    {
        _setmode(_fileno(stdin), _O_BINARY);
        fp = stdin;
    }
    else
    {
        fp = _wfopen(rawPath, L"rb");
        if (!fp)
        {
            std::fprintf(stderr, "HRenderEncodeMp4: failed to open input '%ls'.\n", rawPath);
            return 1;
        }
    }
    std::setvbuf(fp, nullptr, _IOFBF, 16 * 1024 * 1024);

    checkHr(CoInitializeEx(nullptr, COINIT_MULTITHREADED), "CoInitializeEx");
    checkHr(MFStartup(MF_VERSION), "MFStartup");

    {
        ComPtr<IMFAttributes> attrs;
        checkHr(MFCreateAttributes(&attrs, 2), "MFCreateAttributes");
        checkHr(attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE), "EnableHardwareTransforms");

        ComPtr<IMFSinkWriter> writer;
        checkHr(MFCreateSinkWriterFromURL(outPath, nullptr, attrs.Get(), &writer), "MFCreateSinkWriterFromURL");

        ComPtr<IMFMediaType> mediaOut;
        checkHr(MFCreateMediaType(&mediaOut), "MFCreateMediaType out");
        checkHr(mediaOut->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video), "Out Major");
        checkHr(mediaOut->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264), "Out Subtype H264");
        checkHr(mediaOut->SetUINT32(MF_MT_AVG_BITRATE, bitrateMbps * 1000000u), "Out Bitrate");
        checkHr(mediaOut->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive), "Out Progressive");
        checkHr(MFSetAttributeSize(mediaOut.Get(), MF_MT_FRAME_SIZE, width, height), "Out Size");
        checkHr(MFSetAttributeRatio(mediaOut.Get(), MF_MT_FRAME_RATE, fps, 1u), "Out FPS");
        checkHr(MFSetAttributeRatio(mediaOut.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1u, 1u), "Out PAR");
        checkHr(mediaOut->SetUINT32(MF_MT_MPEG2_PROFILE, eAVEncH264VProfile_High), "Out Profile High");

        DWORD streamIndex = 0;
        checkHr(writer->AddStream(mediaOut.Get(), &streamIndex), "AddStream");

        ComPtr<IMFMediaType> mediaIn;
        checkHr(MFCreateMediaType(&mediaIn), "MFCreateMediaType in");
        checkHr(mediaIn->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video), "In Major");
        checkHr(mediaIn->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32), "In Subtype RGB32");
        checkHr(mediaIn->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive), "In Progressive");
        checkHr(MFSetAttributeSize(mediaIn.Get(), MF_MT_FRAME_SIZE, width, height), "In Size");
        checkHr(MFSetAttributeRatio(mediaIn.Get(), MF_MT_FRAME_RATE, fps, 1u), "In FPS");
        checkHr(MFSetAttributeRatio(mediaIn.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1u, 1u), "In PAR");

        checkHr(writer->SetInputMediaType(streamIndex, mediaIn.Get(), nullptr), "SetInputMediaType");
        checkHr(writer->BeginWriting(), "BeginWriting");

        const DWORD frameBytes = width * height * 4u;
        const LONGLONG frameDuration = 10000000LL / LONGLONG(fps);
        std::vector<uint8_t> rowBuf(frameBytes);
        LONGLONG rtStart = 0;
        uint32_t frameCount = 0;
        const size_t pitch = size_t(width) * 4u;

        while (readExact(fp, rowBuf.data(), frameBytes) == frameBytes)
        {
            ComPtr<IMFMediaBuffer> buffer;
            checkHr(MFCreateMemoryBuffer(frameBytes, &buffer), "MFCreateMemoryBuffer");
            BYTE* dst = nullptr;
            checkHr(buffer->Lock(&dst, nullptr, nullptr), "Buffer Lock");
            // Standard bottom-up RGB32 layout ensures every H.264 hardware/software MFT encodes upright frames.
            for (UINT32 y = 0; y < height; ++y)
                std::memcpy(dst + size_t(y) * pitch, rowBuf.data() + size_t(height - 1u - y) * pitch, pitch);
            checkHr(buffer->Unlock(), "Buffer Unlock");
            checkHr(buffer->SetCurrentLength(frameBytes), "SetCurrentLength");

            ComPtr<IMFSample> sample;
            checkHr(MFCreateSample(&sample), "MFCreateSample");
            checkHr(sample->AddBuffer(buffer.Get()), "AddBuffer");
            checkHr(sample->SetSampleTime(rtStart), "SetSampleTime");
            checkHr(sample->SetSampleDuration(frameDuration), "SetSampleDuration");
            checkHr(writer->WriteSample(streamIndex, sample.Get()), "WriteSample");

            rtStart += frameDuration;
            ++frameCount;
        }
        checkHr(writer->Finalize(), "Finalize");
        std::printf("HRenderEncodeMp4: encoded %u frames (%.2f s @ %u fps) -> %ls\n",
                    frameCount, double(frameCount) / double(fps), fps, outPath);
    }

    if (!useStdin && fp)
        std::fclose(fp);
    MFShutdown();
    CoUninitialize();
    return 0;
}
