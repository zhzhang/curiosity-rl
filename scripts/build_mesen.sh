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

# The makefile names the artifact from uname: obj.linux-x64/MesenCore.so,
# obj.osx-arm64/MesenCore.dylib, and so on.
os=$(uname -s)
mach=$(uname -m)
case "$os" in
  Linux) mesenos=linux; shared=MesenCore.so ;;
  Darwin) mesenos=osx; shared=MesenCore.dylib ;;
  *)
    echo "Unsupported OS for the Mesen core: $os" >&2
    exit 1
    ;;
esac
case "$mach" in
  x86_64 | i386 | i686) arch=x64 ;;
  aarch64 | arm64 | arm*) arch=arm64 ;;
  *)
    echo "Unsupported CPU for the Mesen core: $mach" >&2
    exit 1
    ;;
esac

src="$MESEN/InteropDLL/obj.${mesenos}-${arch}/$shared"
if [ ! -f "$src" ]; then
  found=""
  for candidate in "$MESEN"/InteropDLL/obj.*/MesenCore.so "$MESEN"/InteropDLL/obj.*/MesenCore.dylib; do
    if [ -f "$candidate" ]; then
      if [ -n "$found" ]; then
        echo "Expected $src, and more than one Mesen core was built." >&2
        exit 1
      fi
      found=$candidate
    fi
  done
  if [ -z "$found" ]; then
    echo "Mesen core was not produced at $src" >&2
    exit 1
  fi
  src=$found
  shared=$(basename "$src")
fi

mkdir -p "$DEST"
cp "$src" "$DEST/$shared"
echo "Built $DEST/$shared"
