/* Interior samples. Q8 two-stage bilinear, same rounding as blend_rows.
 * a6/a7 and a8/a9 hold the two source-row pairs for the whole view.
 * a10 holds the tap table. a3-a5 are saved around the pixel so the blend can use them.
 */
    .section .iram1, "ax"
    .align 4
    .global paint_fast_view_asm
    .type paint_fast_view_asm, @function

    .equ INV_U, 16
    .equ FY_U, 20
    .equ INV_L, 24
    .equ FY_L, 28
    .equ INV_Y, 32
    .equ YFY, 36
    .equ FAST, 40
    .equ DX0, 44
    .equ DX1, 48
    .equ SFX, 52
    .equ XSLOT, 56
    .equ C00, 60
    .equ C10, 64
    .equ C01, 68
    .equ C11, 72
    .equ TOP, 76
    .equ SAV3, 80
    .equ SAV4, 84
    .equ SAV5, 88

    .macro BLEND row0, row1, invfy, fy
    addx4 a3, a11, a10
    l32i a3, a3, 0
    extui a4, a3, 0, 8
    extui a5, a3, 8, 8
    extui a11, a3, 16, 16
    movi a3, 256
    sub a3, a3, a11
    addx2 a4, a4, a4
    add a4, a4, a15
    add a12, \row0, a4
    l8ui a12, a12, 0
    add a13, \row1, a4
    l8ui a13, a13, 0
    addx2 a5, a5, a5
    add a5, a5, a15
    add a14, \row0, a5
    l8ui a14, a14, 0
    add a4, \row1, a5
    l8ui a4, a4, 0
    mul16u a12, a12, a3
    mul16u a14, a14, a11
    add a12, a12, a14
    mul16u a13, a13, a3
    mul16u a4, a4, a11
    add a13, a13, a4
    l32i a3, a1, \invfy
    l32i a4, a1, \fy
    mul16u a12, a12, a3
    mul16u a13, a13, a4
    add a12, a12, a13
    movi a3, 128
    slli a3, a3, 8
    add a12, a12, a3
    srli a11, a12, 16
    .endm

paint_fast_view_asm:
    entry a1, 128
    l32i a8, a1, 128
    l32i a9, a1, 132
    l32i a11, a1, 136
    movi a12, 256
    sub a13, a12, a11
    s32i a11, a1, FY_U
    s32i a13, a1, INV_U
    l32i a11, a1, 140
    sub a13, a12, a11
    s32i a11, a1, FY_L
    s32i a13, a1, INV_L
    l32i a11, a1, 144
    sub a13, a12, a11
    s32i a11, a1, YFY
    s32i a13, a1, INV_Y
    l32i a12, a1, 148
    s32i a12, a1, FAST
    l32i a10, a1, 152
    beqz a5, .Ldone
.Lloop:
    l16ui a11, a3, 0
    addi a3, a3, 2
    l8ui a15, a4, 0
    addi a4, a4, 1
    l32i a12, a1, FAST
    addx2 a13, a11, a11
    add a13, a13, a13
    add a13, a12, a13
    s32i a3, a1, SAV3
    s32i a4, a1, SAV4
    s32i a5, a1, SAV5
    s32i a11, a1, XSLOT
    l16ui a12, a13, 0
    l16ui a14, a13, 2
    l8ui a13, a13, 4
    s32i a12, a1, DX0
    s32i a14, a1, DX1
    s32i a13, a1, SFX
    l32i a11, a1, DX0
    BLEND a6, a7, INV_U, FY_U
    s32i a11, a1, C00
    l32i a11, a1, DX1
    BLEND a6, a7, INV_U, FY_U
    s32i a11, a1, C10
    l32i a11, a1, DX0
    BLEND a8, a9, INV_L, FY_L
    s32i a11, a1, C01
    l32i a11, a1, DX1
    BLEND a8, a9, INV_L, FY_L
    s32i a11, a1, C11
    l32i a11, a1, C00
    l32i a12, a1, C10
    l32i a13, a1, SFX
    movi a14, 256
    sub a14, a14, a13
    mul16u a11, a11, a14
    mul16u a12, a12, a13
    add a11, a11, a12
    s32i a11, a1, TOP
    l32i a11, a1, C01
    l32i a12, a1, C11
    mul16u a11, a11, a14
    mul16u a12, a12, a13
    add a11, a11, a12
    l32i a12, a1, INV_Y
    l32i a13, a1, YFY
    l32i a14, a1, TOP
    mul16u a14, a14, a12
    mul16u a11, a11, a13
    add a11, a14, a11
    movi a12, 128
    slli a12, a12, 8
    add a11, a11, a12
    srli a11, a11, 16
    movi a12, 255
    min a11, a11, a12
    movi a12, 0
    max a11, a11, a12
    l32i a12, a1, XSLOT
    addx2 a12, a12, a12
    add a12, a12, a15
    add a12, a2, a12
    s8i a11, a12, 0
    l32i a3, a1, SAV3
    l32i a4, a1, SAV4
    l32i a5, a1, SAV5
.Lnext:
    addi a5, a5, -1
    bnez a5, .Lloop
.Ldone:
    retw
    .size paint_fast_view_asm, .-paint_fast_view_asm
