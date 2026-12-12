// SPDX-License-Identifier: GPL-3.0-or-later
// Headless step/framebuffer API compiled into MesenCE's MesenCore.so.
// Copied into InteropDLL by scripts/build_mesen.sh. The NES core polls
// controllers once per frame; this provider supplies port-1 buttons and
// copies the PPU frame out as RGB without a window.

#include "pch.h"
#include "Common.h"

#include "Core/Shared/Emulator.h"
#include "Core/Shared/EmuSettings.h"
#include "Core/Shared/MemoryType.h"
#include "Core/Shared/BaseControlDevice.h"
#include "Core/Shared/Interfaces/IConsole.h"
#include "Core/Shared/Interfaces/IInputProvider.h"
#include "Core/Shared/Video/BaseVideoFilter.h"
#include "Core/Shared/Video/VideoDecoder.h"
#include "Core/Shared/Video/VideoRenderer.h"
#include "Core/NES/Input/NesController.h"
#include "Utilities/FolderUtilities.h"
#include "Utilities/VirtualFile.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {

// Standard NES report bit order: A, B, Select, Start, Up, Down, Left, Right.
// NesController::Buttons indexes the internal bitfield, which is a different order.
void ApplyReport(BaseControlDevice* device, uint8_t report) {
	device->SetBitValue(NesController::Buttons::A, report & 0x01);
	device->SetBitValue(NesController::Buttons::B, report & 0x02);
	device->SetBitValue(NesController::Buttons::Select, report & 0x04);
	device->SetBitValue(NesController::Buttons::Start, report & 0x08);
	device->SetBitValue(NesController::Buttons::Up, report & 0x10);
	device->SetBitValue(NesController::Buttons::Down, report & 0x20);
	device->SetBitValue(NesController::Buttons::Left, report & 0x40);
	device->SetBitValue(NesController::Buttons::Right, report & 0x80);
}

class ButtonProvider : public IInputProvider {
public:
	std::atomic<uint8_t> Report{0};

	bool SetInput(BaseControlDevice* device) override {
		if(device->GetPort() == 0) {
			ApplyReport(device, Report.load());
		}
		return true;
	}
};

std::unique_ptr<Emulator> _emu;
std::unique_ptr<BaseVideoFilter> _filter;
ButtonProvider _buttons;
bool _loaded = false;

// Mesen's 2C02 palette. The core's UserPalette defaults to zeros, which the
// UI normally fills; without it every pixel decodes as black.
constexpr uint32_t kNesPalette[64] = {
	0xFF666666, 0xFF002A88, 0xFF1412A7, 0xFF3B00A4, 0xFF5C007E, 0xFF6E0040, 0xFF6C0600, 0xFF561D00,
	0xFF333500, 0xFF0B4800, 0xFF005200, 0xFF004F08, 0xFF00404D, 0xFF000000, 0xFF000000, 0xFF000000,
	0xFFADADAD, 0xFF155FD9, 0xFF4240FF, 0xFF7527FE, 0xFFA01ACC, 0xFFB71E7B, 0xFFB53120, 0xFF994E00,
	0xFF6B6D00, 0xFF388700, 0xFF0C9300, 0xFF008F32, 0xFF007C8D, 0xFF000000, 0xFF000000, 0xFF000000,
	0xFFFFFEFF, 0xFF64B0FF, 0xFF9290FF, 0xFFC676FF, 0xFFF36AFF, 0xFFFE6ECC, 0xFFFE8170, 0xFFEA9E22,
	0xFFBCBE00, 0xFF88D800, 0xFF5CE430, 0xFF45E082, 0xFF48CDDE, 0xFF4F4F4F, 0xFF000000, 0xFF000000,
	0xFFFFFEFF, 0xFFC0DFFF, 0xFFD3D2FF, 0xFFE8C8FF, 0xFFFBC2FF, 0xFFFEC4EA, 0xFFFECCC5, 0xFFF7D8A5,
	0xFFE4E594, 0xFFCFEF96, 0xFFBDF4AB, 0xFFB3F3CC, 0xFFB5EBF2, 0xFFB8B8B8, 0xFF000000, 0xFF000000,
};

void EnsureFilter() {
	if(_filter || !_emu) {
		return;
	}
	_filter.reset(_emu->GetVideoFilter(true));
	FrameInfo info = {};
	info.Width = 256;
	info.Height = 240;
	_filter->SetBaseFrameInfo(info);
}

} // namespace

extern "C" {

DllExport bool __stdcall HeadlessLoad(const char* romPath, const char* homeFolder) {
	try {
		if(_emu) {
			_emu->UnregisterInputProvider(&_buttons);
			_emu->Release();
			_emu.reset();
			_filter.reset();
			_loaded = false;
		}
		_emu.reset(new Emulator());
		if(homeFolder && homeFolder[0]) {
			FolderUtilities::SetHomeFolder(homeFolder);
		}
		_emu->Initialize(false);
		EmuSettings* settings = _emu->GetSettings();
		settings->GetPreferences().RewindBufferSize = 0;
		settings->GetPreferences().AutoSaveStateDelay = 0;
		settings->GetPreferences().DisableOsd = true;
		settings->GetEmulationConfig().EmulationSpeed = 0;
		// stopRom=false loads the cartridge without starting Emulator::Run.
		// A second thread inside Run() would execute the CPU alongside Step.
		if(!_emu->LoadRom((VirtualFile)romPath, VirtualFile(), false)) {
			std::fprintf(stderr, "HeadlessLoad: Mesen could not load %s\n", romPath);
			return false;
		}
		_emu->GetVideoDecoder()->StopThread();
		_emu->GetVideoRenderer()->StopThread();
		_emu->RegisterInputProvider(&_buttons);
		std::memcpy(_emu->GetSettings()->GetNesConfig().UserPalette, kNesPalette, sizeof(kNesPalette));
		EnsureFilter();
		_loaded = true;
		return true;
	} catch(const std::exception& ex) {
		std::fprintf(stderr, "HeadlessLoad: %s\n", ex.what());
		return false;
	} catch(...) {
		std::fprintf(stderr, "HeadlessLoad: unknown error\n");
		return false;
	}
}

DllExport void __stdcall HeadlessSetButtons(uint8_t report) {
	_buttons.Report.store(report);
}

DllExport bool __stdcall HeadlessStep(void) {
	if(!_loaded || !_emu) {
		return false;
	}
	try {
		std::shared_ptr<IConsole> console = _emu->GetConsole();
		if(!console) {
			return false;
		}
		console->RunFrame();
		return true;
	} catch(const std::exception& ex) {
		std::fprintf(stderr, "HeadlessStep: %s\n", ex.what());
		return false;
	} catch(...) {
		std::fprintf(stderr, "HeadlessStep: unknown error\n");
		return false;
	}
}

DllExport bool __stdcall HeadlessCopyFrame(uint8_t* rgb, int32_t capacity, int32_t* width, int32_t* height) {
	if(!_loaded || !_emu || !_filter || !rgb || !width || !height) {
		return false;
	}
	try {
		PpuFrameInfo frame = _emu->GetPpuFrame();
		if(!frame.FrameBuffer || frame.Width == 0 || frame.Height == 0) {
			return false;
		}
		FrameInfo info = _filter->SendFrame(
			(uint16_t*)frame.FrameBuffer,
			frame.FrameCount,
			0,
			nullptr,
			false
		);
		if(info.Width == 0 || info.Height == 0) {
			return false;
		}
		int32_t pixels = (int32_t)info.Width * (int32_t)info.Height;
		if(pixels < 0 || pixels > capacity) {
			return false;
		}
		const uint32_t* argb = _filter->GetOutputBuffer();
		if(!argb) {
			return false;
		}
		for(int32_t i = 0; i < pixels; i++) {
			uint32_t px = argb[i];
			rgb[i * 3 + 0] = (uint8_t)((px >> 16) & 0xFF);
			rgb[i * 3 + 1] = (uint8_t)((px >> 8) & 0xFF);
			rgb[i * 3 + 2] = (uint8_t)(px & 0xFF);
		}
		*width = (int32_t)info.Width;
		*height = (int32_t)info.Height;
		return true;
	} catch(const std::exception& ex) {
		std::fprintf(stderr, "HeadlessCopyFrame: %s\n", ex.what());
		return false;
	} catch(...) {
		return false;
	}
}

DllExport uint8_t __stdcall HeadlessReadRam(uint16_t address) {
	if(!_loaded || !_emu) {
		return 0;
	}
	ConsoleMemoryInfo ram = _emu->GetMemory(MemoryType::NesInternalRam);
	uint32_t index = (uint32_t)address & 0x07FFu;
	if(!ram.Memory || index >= ram.Size) {
		return 0;
	}
	return ((uint8_t*)ram.Memory)[index];
}

DllExport void __stdcall HeadlessReset(void) {
	if(_loaded && _emu) {
		_emu->Reset();
	}
}

DllExport void __stdcall HeadlessRelease(void) {
	if(!_emu) {
		return;
	}
	_emu->UnregisterInputProvider(&_buttons);
	_emu->Release();
	_filter.reset();
	_emu.reset();
	_loaded = false;
}

}
