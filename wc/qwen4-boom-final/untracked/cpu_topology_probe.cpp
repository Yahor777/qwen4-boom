#include <windows.h>
#include <stdio.h>

int main() {
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        fprintf(stderr, "size query failed gle=%lu\n", GetLastError());
        return 1;
    }
    auto* buf = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION*)malloc(len);
    if (!GetLogicalProcessorInformation(buf, &len)) {
        fprintf(stderr, "query failed gle=%lu\n", GetLastError());
        return 1;
    }
    size_t n = len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
    for (size_t i = 0; i < n; ++i) {
        auto& x = buf[i];
        if (x.Relationship == RelationProcessorCore) {
            printf("core_%zu mask=0x%llx flags=%lu logical=", i, (unsigned long long)x.ProcessorMask, x.ProcessorCore.Flags);
            for (int b = 0; b < 64; ++b) if ((x.ProcessorMask >> b) & 1) printf("%d,", b);
            printf("\n");
        }
    }
    free(buf);
    return 0;
}
