"""Lists audio devices. Put the index or part of the name into config.toml [audio] input_device."""
import sounddevice as sd

print(sd.query_devices())
print("\nDefault input/output:", sd.default.device)
print("\nFor output_device (aplay) see:  aplay -L | grep -E '^(plughw|default)'")
