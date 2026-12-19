#import <Foundation/Foundation.h>
#include <stdio.h>
int main(void) {
    @autoreleasepool {
        // Sample the OS state, without changing any thermal policy.
        NSProcessInfoThermalState value = [[NSProcessInfo processInfo] thermalState];
        switch (value) {
            case NSProcessInfoThermalStateNominal: puts("0"); break;
            case NSProcessInfoThermalStateFair: puts("1"); break;
            case NSProcessInfoThermalStateSerious: puts("2"); break;
            case NSProcessInfoThermalStateCritical: puts("3"); break;
            default: return 1;
        }
        return 0;
    }
}
