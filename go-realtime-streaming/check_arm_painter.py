"""Optional developer test for the two shipped Linux ARM helpers (pyelftools, unicorn)."""
from pathlib import Path
import struct
import numpy as np
from elftools.elf.elffile import ELFFile
from unicorn import Uc, UC_ARCH_ARM64, UC_ARCH_ARM, UC_MODE_ARM
from unicorn.arm_const import (UC_ARM_REG_R0, UC_ARM_REG_SP, UC_ARM_REG_LR,
                               UC_ARM_REG_C1_C0_2, UC_ARM_REG_FPEXC)
from unicorn.arm64_const import UC_ARM64_REG_X0, UC_ARM64_REG_SP, UC_ARM64_REG_LR


def check(bits):
    uc = Uc(UC_ARCH_ARM64 if bits == 64 else UC_ARCH_ARM, UC_MODE_ARM)
    base, end = 0x100000, 0x1f0000
    uc.mem_map(base,0x400000)
    with (Path(__file__).parent / "go" / f"align{bits}.so").open("rb") as f:
        elf = ELFFile(f)
        symbols = elf.get_section_by_name(".dynsym")
        entry = base + symbols.get_symbol_by_name("paint_aligned_v1")[0]["st_value"]
        scatter_entry = base + symbols.get_symbol_by_name("scatter_tiles_v1")[0]["st_value"]
        residual_entry = base + symbols.get_symbol_by_name("paint_residual_v1")[0]["st_value"]
        missing = [s.name for s in symbols.iter_symbols() if s.name and s["st_shndx"]=="SHN_UNDEF"]
        assert not missing, missing
        for segment in elf.iter_segments():
            if segment["p_type"] == "PT_LOAD":
                uc.mem_write(base+segment["p_vaddr"],segment.data())
    dst, src, sp = 0x200000, 0x300000, 0x400000
    for w, height, pad, b, r in [(1440,17,0,2,-2),(1440,16,64,-6,5),(121,34,8,0,3)]:
        a = np.random.default_rng(28).integers(0,256,(height,w,4),np.uint8)
        stride = w*4+pad
        uc.mem_write(src,a.tobytes())
        uc.mem_write(dst,b"\xff"*(height*stride))
        if bits==32:
            uc.reg_write(UC_ARM_REG_C1_C0_2,0xf00000)
            uc.reg_write(UC_ARM_REG_FPEXC,1<<30)
            uc.reg_write(UC_ARM_REG_SP,sp)
            uc.reg_write(UC_ARM_REG_LR,end)
            uc.mem_write(sp,struct.pack("<iii",stride,b,r))
            for i,value in enumerate((dst,src,w,height)):
                uc.reg_write(UC_ARM_REG_R0+i,value)
        else:
            uc.reg_write(UC_ARM64_REG_SP,sp)
            uc.reg_write(UC_ARM64_REG_LR,end)
            for i,value in enumerate((dst,src,w,height,stride,b,r)):
                uc.reg_write(UC_ARM64_REG_X0+i,value)
        uc.emu_start(entry,end,count=2000000)
        actual = np.frombuffer(uc.mem_read(dst,height*stride),np.uint8).reshape(height,stride)
        a[:,:,0] = np.roll(a[:,:,0],-b,axis=0)
        a[:,:,2] = np.roll(a[:,:,2],-r,axis=0)
        np.testing.assert_array_equal(actual[:,:4*w],a.reshape(height,-1))
        assert (actual[:,4*w:]==255).all()

    def call(function, args):
        uc.reg_write(UC_ARM_REG_SP if bits == 32 else UC_ARM64_REG_SP, sp)
        uc.reg_write(UC_ARM_REG_LR if bits == 32 else UC_ARM64_REG_LR, end)
        if bits == 32:
            uc.reg_write(UC_ARM_REG_C1_C0_2, 0xf00000)
            uc.reg_write(UC_ARM_REG_FPEXC, 1 << 30)
            for index, value in enumerate(args[:4]):
                uc.reg_write(UC_ARM_REG_R0 + index, value)
            if args[4:]:
                uc.mem_write(sp, struct.pack("<" + "i" * len(args[4:]), *args[4:]))
        else:
            for index, value in enumerate(args):
                uc.reg_write(UC_ARM64_REG_X0 + index, value)
        uc.emu_start(function, end, count=5000000)

    screen, tile, cols, stride = 64, 32, 2, 64 * 4 + 8
    bitmap_addr = 0x350000
    mosaic = np.zeros((tile, screen, 4), np.uint8)
    mosaic[:, :tile] = 10
    mosaic[:, tile:] = 20
    mosaic[:, :, 3] = 255
    uc.mem_write(src, mosaic.tobytes())
    uc.mem_write(bitmap_addr, bytes([0b1001]))
    uc.mem_write(dst, b"\xff" * (screen * stride))
    call(scatter_entry, [dst, src, bitmap_addr, screen, screen, stride, tile, cols])
    painted = np.frombuffer(uc.mem_read(dst, screen * stride), np.uint8).reshape(screen, stride)
    np.testing.assert_array_equal(painted[:tile, : tile * 4].reshape(tile, tile, 4), mosaic[:, :tile])
    np.testing.assert_array_equal(painted[tile:, tile * 4 : screen * 4].reshape(tile, tile, 4), mosaic[:, tile:])
    assert (painted[:tile, tile * 4 : screen * 4] == 255).all()
    assert (painted[:, screen * 4 :] == 255).all()

    width, height, stride = 8, 4, 8 * 4 + 4
    base_px = np.zeros((height, width, 4), np.uint8)
    base_px[:, :, 0] = 250
    base_px[:, :, 1] = 10
    base_px[:, :, 3] = 9
    delta = np.zeros_like(base_px)
    delta[:, :, 0] = 200
    delta[:, :, 1] = 40
    delta[:, :, 3] = 77
    frame = np.full((height, stride), 255, np.uint8)
    frame[:, : width * 4] = base_px.reshape(height, -1)
    uc.mem_write(dst, frame.tobytes())
    uc.mem_write(src, delta.tobytes())
    call(residual_entry, [dst, src, width, height, stride])
    added = np.frombuffer(uc.mem_read(dst, height * stride), np.uint8).reshape(height, stride)
    pixels = added[:, : width * 4].reshape(height, width, 4)
    assert (pixels[:, :, 0] == 255).all() and (pixels[:, :, 1] == 0).all()
    assert (pixels[:, :, 2] == 0).all() and (pixels[:, :, 3] == 9).all()
    assert (added[:, width * 4 :] == 255).all()
    print(bits,"passed")


if __name__ == "__main__":
    check(64)
    check(32)
