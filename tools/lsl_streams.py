"""List LSL streams and measure the real rate / value range of each for a few seconds (channel check)."""
import time
import numpy as np
import pylsl

streams = pylsl.resolve_streams(wait_time=3.0)
print("LSL streams found: %d" % len(streams))
inlets = []
for s in streams:
    print("  name=%-14s type=%-14s ch=%d  nominal=%.0f Hz" % (s.name(), s.type(), s.channel_count(), s.nominal_srate()))
    inlets.append((s, pylsl.StreamInlet(s, max_chunklen=32)))
data = {id(s): [] for s, _ in inlets}
t0 = time.time()
while time.time() - t0 < 6.0:
    for s, inl in inlets:
        d, _ = inl.pull_chunk(timeout=0.0, max_samples=2048)
        if d:
            data[id(s)].extend(d)
    time.sleep(0.02)
print("\n6 s measurement:")
for s, inl in inlets:
    x = np.asarray(data[id(s)], float)
    n = len(x)
    labels = []
    try:
        ch = inl.info().desc().child("channels").child("channel")
        for _ in range(s.channel_count()):
            labels.append(ch.child_value("label") or "?")
            ch = ch.next_sibling()
    except Exception:
        pass
    print("[%s %s] %d samples = %.1f Hz" % (s.name(), s.type(), n, n / 6.0))
    if n:
        for i in range(x.shape[1]):
            lab = labels[i] if i < len(labels) else "ch%d" % i
            c = x[:, i]
            flat = "  <-- FLAT (no signal)" if np.std(c) < 1e-6 else ""
            print("    %-10s mean %9.2f  std %8.2f  min %9.2f  max %9.2f%s" % (lab, c.mean(), c.std(), c.min(), c.max(), flat))
    else:
        print("    NO DATA")
