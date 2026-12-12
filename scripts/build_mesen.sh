#!/bin/sh
# Build MesenCE's shared core with the headless step API.
# The emulator checkout lives next to this repo. ROM bytes are not part of the build.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
MESEN="${MESEN_SRC:-$(CDPATH= cd -- "$ROOT/.." && pwd)/MesenCE}"
GLUE="$ROOT/third_party/mesen_headless/HeadlessApi.cpp"
DEST="$ROOT/.mesen/lib"

if [ ! -d "$MESEN/Core" ]; then
  echo "MesenCE checkout not found at $MESEN" >&2
  echo "Clone https://github.com/nesdev-org/MesenCE there, or set MESEN_SRC." >&2
  exit 1
fi

cp "$GLUE" "$MESEN/InteropDLL/HeadlessApi.cpp"

python3 - "$MESEN/Core/Shared/Emulator.cpp" "$MESEN/Core/Shared/Video/VideoDecoder.cpp" <<'PY'
import pathlib, sys
emu, decoder = map(pathlib.Path, sys.argv[1:])
text = emu.read_text()
if "if(_frameLimiter)" not in text:
    needle = "\t\t_frameLimiter->ProcessFrame();"
    guard = "\t\tif(_frameLimiter) {\n\t\t_frameLimiter->ProcessFrame();"
    if needle not in text:
        raise SystemExit("frame limiter call site not found; MesenCE layout changed")
    text = text.replace(needle, guard, 1)
    old = "\t\t_console->GetControlManager()->ProcessEndOfFrame();"
    new = "\t\t}\n\t\t_console->GetControlManager()->ProcessEndOfFrame();"
    if old not in text:
        raise SystemExit("control-manager end-of-frame call not found")
    text = text.replace(old, new, 1)
    emu.write_text(text)

text = decoder.read_text()
old = "\tif(_emu->IsRunAheadFrame()) {\n\t\treturn;\n\t}"
new = (
    "\t// Headless stepping decodes the PPU buffer on the caller thread.\n"
    "\tif(!_decodeThread || _emu->IsRunAheadFrame()) {\n"
    "\t\treturn;\n"
    "\t}"
)
if "if(!_decodeThread || _emu->IsRunAheadFrame())" not in text:
    if old not in text:
        raise SystemExit("VideoDecoder::UpdateFrame guard not found")
    decoder.write_text(text.replace(old, new, 1))
PY

# LTO is off so the link fits in a small machine. DEBUG=1 compiles faster and
# is enough to step the NES. Default to g++: Ubuntu's clang often selects a
# GCC major whose C++ headers are not installed, while g++ uses its own.
JOBS="${JOBS:-2}"
# Static libstdc++ collides with PyTorch's copy and corrupts the heap.
make -C "$MESEN" -j"$JOBS" core LTO=false DEBUG="${DEBUG:-1}" USE_GCC="${USE_GCC:-true}" STATICLINK=false

mkdir -p "$DEST"
cp "$MESEN/InteropDLL/obj.linux-x64/MesenCore.so" "$DEST/MesenCore.so"
echo "Built $DEST/MesenCore.so"
