#include <windows.h>
#include <dxgi.h>
#include <stdio.h>
#include <wchar.h>

#pragma comment(lib, "dxgi.lib")

int main() {
    IDXGIFactory* factory = nullptr;
    HRESULT hr = CreateDXGIFactory(__uuidof(IDXGIFactory), (void**)&factory);
    if (FAILED(hr) || factory == nullptr) {
        fprintf(stderr, "CreateDXGIFactory failed hr=0x%lx\n", hr);
        return 1;
    }
    for (UINT i = 0;; ++i) {
        IDXGIAdapter* adapter = nullptr;
        hr = factory->EnumAdapters(i, &adapter);
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr) || adapter == nullptr) {
            fprintf(stderr, "EnumAdapters %u failed hr=0x%lx\n", i, hr);
            continue;
        }
        DXGI_ADAPTER_DESC desc = {};
        if (SUCCEEDED(adapter->GetDesc(&desc))) {
            wprintf(L"adapter=%u name=%s vendor=0x%04x device=0x%04x dedicated_video=%llu dedicated_system=%llu shared_system=%llu\n",
                i, desc.Description, desc.VendorId, desc.DeviceId,
                (unsigned long long)desc.DedicatedVideoMemory,
                (unsigned long long)desc.DedicatedSystemMemory,
                (unsigned long long)desc.SharedSystemMemory);
        }
        adapter->Release();
    }
    factory->Release();
    return 0;
}
