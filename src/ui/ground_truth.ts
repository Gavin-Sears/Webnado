// The "Compare with ground truth" switch
const listeners = new Set<(enabled: boolean) => void>();

export const groundTruth = {
    enabled: false,
    set(enabled: boolean) {
        this.enabled = enabled;
        listeners.forEach(listener => listener(enabled));
    },
    onChange(listener: (enabled: boolean) => void) {
        listeners.add(listener);
        return () => listeners.delete(listener);
    }
};
