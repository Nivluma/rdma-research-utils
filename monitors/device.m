#import <Metal/Metal.h>
#include <stdio.h>
int main(void) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) return 1;
        printf("%s working_set=%llu max_buffer=%lu allocated=%lu unified=%d\n", d.name.UTF8String, d.recommendedMaxWorkingSetSize, (unsigned long)d.maxBufferLength, (unsigned long)d.currentAllocatedSize, (int)d.hasUnifiedMemory);
    }
}
