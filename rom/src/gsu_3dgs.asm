; ============================================================================
; SNES SuperFX (GSU-2 @ 21.47 MHz) Real-Time 3D Gaussian Splatting Engine
; with 6 Real-Time Programmable 3DGS VFX Geometry Shaders (VFX_SPEC.md v1)
; ============================================================================
; Every GSU-2 code block is strictly <= 512 bytes (100% I-cache resident!):
;   - Block 0 ($01:8000): GsuMain       — Init, Clear FB/Buckets, Camera R, VFX Dispatch
;   - Block 1 ($01:8200): GsuTransform  — Original FX:OFF Transform/Sort (100% untouched!)
;   - Block 2 ($01:8400): GsuRasterize  — Original Back-to-Front Gaussian/PTS Rasterizer
;   - Block 3 ($01:8600): GsuVfxRelight — 5-5-5 Normal Unpack + Orbiting 3D Light + LIGHT_REMAP
;   - Block 4 ($01:8800): GsuVfxTwist   — 3D Tornado Helix Twist via SIN_LUT + FMULT;ROL
;   - Block 5 ($01:8A00): GsuVfxWobble  — 3D Jelly Wave + Organic Breathing Scale
;   - Block 6 ($01:8C00): GsuVfxShatter — Radial Explosion + Helical Swirl + Shard Shrink
;   - Block 7 ($01:8E00): GsuVfxSlice   — Hologram MRI Y-Clip Plane + White/Gold Laser Edge
;   - Block 8 ($01:9000): GsuVfxMorph   — 3D Particle Scene Morph (A <-> B) + Stardust Flash
;   - Block 9 ($01:9200): GsuXformSram  — Transform/Project/Sort from SRAM !VFX_BUF
; ============================================================================

; ---- Cart SRAM Variables ($70:0000..$70:01FF, RAMBR = $00, LMS/SMS even) ----
!V_YAW       = $0000
!V_PITCH     = $0002
!V_CAMDIST   = $0004
!V_NSPLATS   = $0006
!V_SPLOFF    = $0008
!V_SPLBANK   = $000A
!V_VISCNT    = $000C
!V_R00       = $000E
!V_R01       = $0010
!V_R02       = $0012
!V_R10       = $0014
!V_R11       = $0016
!V_R12       = $0018
!V_R20       = $001A
!V_R21       = $001C
!V_R22       = $001E
!V_CAM_REL   = $0020    ; cam_dist - 8192
!V_SPLAT_RAD = $0022
!V_COL_OP    = $0024    ; low=color_idx, high=opacity_q6
!V_SPLAT_IDX = $0026
!V_PROJ_PTR  = $0028
!V_ZIDX      = $002A
!V_SX_BIAS   = $002C    ; sx + 16
!V_RPX       = $002E
!V_SPLCUR    = $0030
!V_BUCKET    = $0032
!V_NEXT      = $0034
!V_OX        = $0036
!V_OY        = $0038
!V_X0        = $003A
!V_SPAN_W    = $003C
!V_SPAN_H    = $003E
!V_GSTEP     = $0040
!V_BX_OFF    = $0042
!V_QUAD_CNT  = $0044
!V_REM       = $0046
!V_RMODE     = $0048    ; 0 = Full Gaussian Blend, 1 = Splat-Center Point Cloud
!V_BAYER_DUP = $0050    ; 32 bytes ($0050..$006F): 4 rows x 8 bytes

; ---- VFX Shader Parameters & Scratch ($70:0070..$70:009E) ----
!V_VFX_MODE  = $0070    ; 0=OFF, 1=RELIGHT, 2=TWIST, 3=WOBBLE, 4=SHATTER, 5=SLICE, 6=MORPH
!V_VFX_PHASE = $0072    ; 0..255
!V_SCENE_IDX = $0074    ; active scene index (0..3)
!V_NSPLATS_B = $0076    ; Scene B splat count (MORPH)
!V_SPLOFF_B  = $0078    ; Scene B splats offset (MORPH)
!V_SPLBANK_B = $007A    ; Scene B splats ROM bank (MORPH)
!V_VFX_NACT  = $007C    ; active splat count emitted into !VFX_BUF
!V_VFX_PTR   = $007E    ; write/read pointer in !VFX_BUF
!V_FX_P0     = $0080    ; per-frame uniform 0
!V_FX_P1     = $0082    ; per-frame uniform 1
!V_FX_P2     = $0084    ; per-frame uniform 2
!V_FX_P3     = $0086    ; per-frame uniform 3
!V_FX_P4     = $0088    ; per-frame uniform 4
!V_SPLCUR_B  = $008A    ; Scene B cursor (MORPH)
!V_CNTA      = $008C    ; Scene A wrap counter (MORPH)
!V_CNTB      = $008E    ; Scene B wrap counter (MORPH)

!BUCKET_HEAD = $0200    ; 256 x u16 ($0200..$03FF)
!FB_BASE     = $0400    ; SCBR=$01: 160x128 8bpp = 20,480B ($0400..$53FF)
!PROJ_BASE   = $5400    ; up to 2048 x 8B ($5400..$93FF)
!VFX_BUF     = $9400    ; up to 2048 x 12B ($9400..$F3FF)

; ---- ROM Bank $41 LUT offsets ----
!LUT_BANK    = $41
!SIN_LUT     = $0000    ; 256 x i16
!INV_Z_LUT   = $0200    ; 256 x i16
!GAUSS_OFF   = $0400    ; 16 x u16
!BAYER_ROM   = $0420    ; 32B duplicated Bayer4x4
!LIGHT_REMAP = $2000    ; 4 x 1024B per-scene (3x256B + 256B pad)

; ============================================================================
; CACHE BLOCK 0 ($01:8000 .. <= $01:81FF): Init, Clear FB/Buckets, Camera R, Dispatch
; ============================================================================
org $018000
arch superfx

GsuMain:
    cache
    ibt r0, #$00
    ramb                    ; RAMBR = $00 (Bank $70)
    cmode                   ; POR = $00 (color 0 transparent, normal plot)
    ibt r0, #!LUT_BANK
    romb                    ; ROMBR = $41

    ; 1. Copy 32-byte BAYER4_DUP from $41:0420 -> SRAM $70:0050
    iwt r14, #!BAYER_ROM
    ibt r3, #!V_BAYER_DUP
    ibt r12, #32
    move r13, r15
.copy_bayer:
    getb
    inc r14
    stb (r3)
    inc r3
    loop
    nop

    ; 2. Fast-clear 20,480B framebuffer ($0400..$53FF) = 2560 x 4 words
    ibt r0, #$00
    iwt r3, #!FB_BASE
    iwt r12, #2560
    move r13, r15
.clr_fb:
    stw (r3) : inc r3 : inc r3
    stw (r3) : inc r3 : inc r3
    stw (r3) : inc r3 : inc r3
    stw (r3) : inc r3 : inc r3
    loop
    nop

    ; 3. Clear BUCKET_HEAD[256] ($0200..$03FF) to $FFFF
    ibt r0, #$FF            ; sign-extended to $FFFF!
    iwt r3, #!BUCKET_HEAD
    iwt r12, #256
    move r13, r15
.clr_bkt:
    stw (r3)
    inc r3
    inc r3
    loop
    nop

    ; 4. Compute camera rotation matrix R(yaw, pitch) from SIN_LUT ($41:0000)
    lms r1, (!V_YAW)
    iwt r3, #$00FF
    from r1 : and r3
    add r0                  ; (yaw & 255) * 2
    move r14, r0
    to r7 : getb : inc r14
    with r7 : getbh         ; R7 = sy

    iwt r4, #64
    from r1 : add r4
    and r3
    add r0
    move r14, r0
    to r8 : getb : inc r14
    with r8 : getbh         ; R8 = cy

    lms r1, (!V_PITCH)
    from r1 : and r3
    add r0
    move r14, r0
    to r9 : getb : inc r14
    with r9 : getbh         ; R9 = sp

    from r1 : add r4
    and r3
    add r0
    move r14, r0
    to r10 : getb : inc r14
    with r10 : getbh        ; R10 = cp

    ; R00 = cy, R01 = 0, R02 = sy, R11 = cp, R21 = sp
    sms (!V_R00), r8
    ibt r0, #$00
    sms (!V_R01), r0
    sms (!V_R02), r7
    sms (!V_R11), r10
    sms (!V_R21), r9

    ; R10 = (sp * sy) >> 15  via FMULT; ROL
    move r6, r7
    from r9 : fmult : rol
    sms (!V_R10), r0

    ; R20 = (-cp * sy) >> 15
    ibt r0, #$00 : sub r10
    fmult : rol
    sms (!V_R20), r0

    ; R12 = (-sp * cy) >> 15
    move r6, r8
    ibt r0, #$00 : sub r9
    fmult : rol
    sms (!V_R12), r0

    ; R22 = (cp * cy) >> 15
    from r10 : fmult : rol
    sms (!V_R22), r0

    ; 5. Init transform state
    lms r0, (!V_CAMDIST)
    iwt r3, #8192
    sub r3
    sms (!V_CAM_REL), r0

    ibt r0, #$00
    sms (!V_VISCNT), r0
    sms (!V_SPLAT_IDX), r0
    iwt r0, #!PROJ_BASE
    sms (!V_PROJ_PTR), r0
    iwt r0, #!VFX_BUF
    sms (!V_VFX_PTR), r0
    lms r0, (!V_SPLOFF)
    sms (!V_SPLCUR), r0

    ; 6. Dispatch by V_VFX_MODE (0=OFF -> Block 1, 1..6 -> Blocks 3..8)
    lms r0, (!V_VFX_MODE)
    moves r0, r0
    bne .chk_fx1 : nop
    iwt r15, #GsuTransform : nop
.chk_fx1:
    dec r0 : bne .chk_fx2 : nop
    iwt r15, #GsuVfxRelight : nop
.chk_fx2:
    dec r0 : bne .chk_fx3 : nop
    iwt r15, #GsuVfxTwist : nop
.chk_fx3:
    dec r0 : bne .chk_fx4 : nop
    iwt r15, #GsuVfxWobble : nop
.chk_fx4:
    dec r0 : bne .chk_fx5 : nop
    iwt r15, #GsuVfxShatter : nop
.chk_fx5:
    dec r0 : bne .chk_fx6 : nop
    iwt r15, #GsuVfxSlice : nop
.chk_fx6:
    iwt r15, #GsuVfxMorph : nop

GsuBlock0End:
assert pc() <= $018200, "GSU Cache Block 0 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 1 ($01:8200 .. <= $01:83FF): Original FX:OFF Transform & Sort
; (100% UNCHANGED from SPEC.md v1 — guarantees 0.000000 MAE on FX:OFF!)
; ============================================================================
org $018200

GsuTransform:
    cache
    lms r12, (!V_NSPLATS)
    moves r12, r12
    bne .xform_loop
    nop
    iwt r15, #GsuRasterize
    nop

.xform_loop:
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLCUR)

    to r7 : getb : inc r14
    with r7 : getbh : inc r14
    to r8 : getb : inc r14
    with r8 : getbh : inc r14
    to r9 : getb : inc r14
    with r9 : getbh : inc r14
    getb : inc r14
    getbh : inc r14
    sms (!V_SPLAT_RAD), r0
    getb : inc r14
    getbh : inc r14
    sms (!V_COL_OP), r0
    inc r14 : inc r14       ; skip 2 pad/normal bytes in FX:OFF
    sms (!V_SPLCUR), r14

    lms r6, (!V_R20)
    from r7 : to r3 : fmult
    lms r6, (!V_R21)
    from r8 : fmult
    with r3 : add r0
    lms r6, (!V_R22)
    from r9 : fmult
    with r3 : add r0
    lms r0, (!V_CAM_REL)
    add r3
    bpl .z_near_ok
    nop
    iwt r15, #.xform_cull
    nop
.z_near_ok:

    add r0
    hib
    sms (!V_ZIDX), r0

    move r3, r0
    ibt r0, #!LUT_BANK
    romb
    from r3 : add r3
    iwt r4, #!INV_Z_LUT
    to r14 : add r4
    to r4 : getb : inc r14
    with r4 : getbh

    move r6, r4
    lms r0, (!V_SPLAT_RAD)
    fmult
    ibt r3, #1
    cmp r3
    bge .r_min_ok
    nop
    ibt r0, #1
.r_min_ok:
    ibt r3, #15
    cmp r3
    blt .r_max_ok
    nop
    ibt r0, #15
.r_max_ok:
    move r5, r0

    lms r6, (!V_R00)
    from r7 : to r3 : fmult
    lms r6, (!V_R02)
    from r9 : fmult
    with r3 : add r0

    move r6, r4
    from r3 : fmult
    ibt r3, #80
    add r3

    to r3 : add r5
    bpl .x_lo_ok
    nop
    iwt r15, #.xform_cull
    nop
.x_lo_ok:
    to r3 : sub r5
    iwt r1, #160
    from r3 : cmp r1
    blt .x_hi_ok
    nop
    iwt r15, #.xform_cull
    nop
.x_hi_ok:
    ibt r3, #16
    add r3
    sms (!V_SX_BIAS), r0

    lms r6, (!V_R10)
    from r7 : to r3 : fmult
    lms r6, (!V_R11)
    from r8 : fmult
    with r3 : add r0
    lms r6, (!V_R12)
    from r9 : fmult
    with r3 : add r0

    move r6, r4
    from r3 : fmult
    ibt r3, #64
    from r3 : sub r0

    to r3 : add r5
    bmi .xform_cull
    nop
    to r3 : sub r5
    iwt r1, #128
    from r3 : cmp r1
    bge .xform_cull
    nop
    ibt r3, #16
    add r3

    lms r3, (!V_PROJ_PTR)
    move r11, r3

    swap
    lms r1, (!V_SX_BIAS)
    or r1
    stw (r3) : inc r3 : inc r3

    lms r0, (!V_COL_OP)
    move r4, r0
    swap
    iwt r1, #$FF00
    and r1
    or r5
    stw (r3) : inc r3 : inc r3

    lms r0, (!V_SPLAT_IDX)
    and #15
    swap
    to r1 : from r4 : hib
    or r1
    stw (r3) : inc r3 : inc r3

    lms r0, (!V_ZIDX)
    add r0
    iwt r1, #!BUCKET_HEAD
    to r4 : add r1
    ldw (r4)
    stw (r3) : inc r3 : inc r3
    from r11 : stw (r4)

    sms (!V_PROJ_PTR), r3
    lms r0, (!V_VISCNT)
    inc r0
    sms (!V_VISCNT), r0
    bra .xform_cull
    nop

.xform_cull_far:
.xform_cull:
    lms r0, (!V_SPLAT_IDX)
    inc r0
    sms (!V_SPLAT_IDX), r0
    dec r12
    beq .xform_done
    nop
    iwt r15, #.xform_loop
    nop

.xform_done:
    iwt r15, #GsuRasterize
    nop

GsuBlock1End:
assert pc() <= $018400, "GSU Cache Block 1 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 2 ($01:8400 .. <= $01:85FF): Back-to-Front Rasterizer + PLOT
; (100% UNCHANGED — works seamlessly with BOTH FX:OFF and all 6 VFX modes!)
; ============================================================================
org $018400

GsuRasterize:
    cache
    ibt r0, #!LUT_BANK
    romb

    iwt r0, #510
    sms (!V_BUCKET), r0

.bkt_loop:
    lms r0, (!V_BUCKET)
    iwt r3, #!BUCKET_HEAD
    to r3 : add r3
    ldw (r3)
    inc r0
    bne .has_node
    nop
    iwt r15, #.next_bkt
    nop
.has_node:
    dec r0

.node_loop:
    move r3, r0
    to r4 : ldw (r3) : inc r3 : inc r3
    to r5 : ldw (r3) : inc r3 : inc r3
    to r6 : ldw (r3) : inc r3 : inc r3
    ldw (r3)
    sms (!V_NEXT), r0

    from r5 : hib
    color

    lms r0, (!V_RMODE)
    moves r0, r0
    beq .full_gauss
    nop
    from r4 : lob : ibt r3, #16 : sub r3
    bmi .pt_done : nop
    move r1, r0
    iwt r3, #159 : from r1 : cmp r3 : bge .pt_done : nop
    from r4 : hib : ibt r3, #16 : sub r3
    bmi .pt_done : nop
    move r2, r0
    iwt r3, #127 : from r2 : cmp r3 : bge .pt_done : nop
    plot : plot
    dec r1 : dec r1 : inc r2
    plot : plot
.pt_done:
    iwt r15, #.splat_done
    nop

.full_gauss:
    from r5 : to r8 : lob
    from r6 : to r7 : lob
    from r6 : hib
    to r3 : and #3
    sms (!V_OX), r3
    lsr : lsr : and #3
    sms (!V_OY), r0

    from r8 : to r9 : add r8
    inc r9

    from r4 : lob
    ibt r3, #16
    sub r3
    move r10, r0
    sub r8
    ibt r11, #0
    bpl .x0_ok
    nop
    ibt r11, #0
    with r11 : sub r0
    ibt r0, #0
.x0_ok:
    sms (!V_X0), r0
    move r3, r0
    lms r0, (!V_OX)
    add r3 : and #3
    sms (!V_BX_OFF), r0

    from r10 : add r8
    iwt r1, #160
    cmp r1
    blt .x1_ok
    nop
    iwt r0, #159
.x1_ok:
    sub r3 : inc r0
    move r3, r0
    from r9 : sub r3
    sms (!V_GSTEP), r0
    from r3 : and #3
    sms (!V_REM), r0
    from r3 : lsr : lsr
    sms (!V_QUAD_CNT), r0

    from r4 : hib
    ibt r3, #16
    sub r3
    move r10, r0
    sub r8
    ibt r3, #0
    bpl .y0_ok
    nop
    ibt r3, #0
    with r3 : sub r0
    ibt r0, #0
.y0_ok:
    move r2, r0
    from r10 : add r8
    iwt r1, #128
    cmp r1
    blt .y1_ok
    nop
    ibt r0, #127
.y1_ok:
    sub r2 : inc r0
    sms (!V_SPAN_H), r0

    from r8 : add r8
    iwt r1, #!GAUSS_OFF
    to r14 : add r1
    getb : inc r14
    getbh
    add r11
    move r10, r0
    from r3 : umult r9
    to r14 : add r10

.row_loop:
    lms r0, (!V_OY)
    add r2 : and #3
    add r0 : add r0 : add r0
    lms r3, (!V_BX_OFF)
    add r3
    ibt r3, #!V_BAYER_DUP
    to r8 : add r3
    to r3 : ldb (r8) : inc r8
    to r4 : ldb (r8) : inc r8
    to r5 : ldb (r8) : inc r8
    to r6 : ldb (r8)

    lms r1, (!V_X0)

    lms r12, (!V_QUAD_CNT)
    moves r12, r12
    beq .do_rem
    nop
    move r13, r15
.quad_loop:
    getb : inc r14 : mult r7 : hib
    from r3 : cmp r0 : bge .q0 : inc r1 : dec r1 : plot
.q0:
    getb : inc r14 : mult r7 : hib
    from r4 : cmp r0 : bge .q1 : inc r1 : dec r1 : plot
.q1:
    getb : inc r14 : mult r7 : hib
    from r5 : cmp r0 : bge .q2 : inc r1 : dec r1 : plot
.q2:
    getb : inc r14 : mult r7 : hib
    from r6 : cmp r0 : bge .q3 : inc r1 : dec r1 : plot
.q3:
    loop
    nop

.do_rem:
    lms r12, (!V_REM)
    moves r12, r12
    beq .row_next
    nop
    getb : inc r14 : mult r7 : hib
    from r3 : cmp r0 : bge .t0 : inc r1 : dec r1 : plot
.t0:
    dec r12 : beq .row_next : nop
    getb : inc r14 : mult r7 : hib
    from r4 : cmp r0 : bge .t1 : inc r1 : dec r1 : plot
.t1:
    dec r12 : beq .row_next : nop
    getb : inc r14 : mult r7 : hib
    from r5 : cmp r0 : bge .row_next : inc r1 : dec r1 : plot

.row_next:
    lms r0, (!V_GSTEP)
    with r14 : add r0
    inc r2
    lms r0, (!V_SPAN_H)
    dec r0
    sms (!V_SPAN_H), r0
    beq .splat_done
    nop
    iwt r15, #.row_loop
    nop

.splat_done:
    lms r0, (!V_NEXT)
    inc r0
    beq .next_bkt
    nop
    dec r0
    iwt r15, #.node_loop
    nop

.next_bkt:
    lms r0, (!V_BUCKET)
    dec r0 : dec r0
    sms (!V_BUCKET), r0
    bmi .all_done
    nop
    iwt r15, #.bkt_loop
    nop

.all_done:
    rpix
    stop
    nop

GsuBlock2End:
assert pc() <= $018600, "GSU Cache Block 2 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 3 ($01:8600 .. <= $01:87FF): VFX Mode 1 — RELIGHT
; Orbiting 3D directional light + 5-5-5 normal unpack + 4-band LIGHT_REMAP
; ============================================================================
org $018600

GsuVfxRelight:
    cache
    ibt r0, #!LUT_BANK
    romb

    ; Compute Lx = fmult(SIN_LUT[phase], 116), Ly = 28, Lz = -fmult(COS_LUT[phase], 116)
    lms r1, (!V_VFX_PHASE)
    iwt r3, #$00FF
    from r1 : and r3 : add r0
    move r14, r0
    getb : inc r14 : getbh
    ibt r6, #116
    fmult
    sms (!V_FX_P0), r0      ; Lx

    ibt r0, #28
    sms (!V_FX_P1), r0      ; Ly

    ibt r4, #64
    from r1 : add r4 : and r3 : add r0
    move r14, r0
    getb : inc r14 : getbh
    fmult
    move r4, r0
    ibt r0, #0 : sub r4
    sms (!V_FX_P2), r0      ; Lz = -fmult(COS, 116)

    ; Compute scene LIGHT_REMAP base = $2000 + (scene_idx << 10)
    lms r0, (!V_SCENE_IDX)
    lob : swap : add r0 : add r0
    iwt r1, #!LIGHT_REMAP
    add r1
    sms (!V_FX_P3), r0      ; remap_base

    lms r12, (!V_NSPLATS)
    sms (!V_VFX_NACT), r12
    moves r12, r12
    bne .rel_loop : nop
    iwt r15, #GsuXformSram : nop

.rel_loop:
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLCUR)
    lms r2, (!V_VFX_PTR)

    ; Copy x, y, z, rad directly to !VFX_BUF (words 0..3)
    getb : inc r14 : getbh : inc r14 : stw (r2) : inc r2 : inc r2
    getb : inc r14 : getbh : inc r14 : stw (r2) : inc r2 : inc r2
    getb : inc r14 : getbh : inc r14 : stw (r2) : inc r2 : inc r2
    getb : inc r14 : getbh : inc r14 : stw (r2) : inc r2 : inc r2
    to r11 : getb : inc r14
    with r11 : getbh : inc r14      ; R11 = col_op
    getb : inc r14 : getbh : inc r14 ; R0 = flags (packed 5-5-5 normal)
    sms (!V_SPLCUR), r14

    ; Unpack 5-5-5 normal & compute dot = nx*Lx + ny*Ly + nz*Lz
    ibt r3, #31
    ibt r4, #15
    move r1, r0
    and r3 : sub r4
    lms r6, (!V_FX_P0)
    mult r6
    move r5, r0

    from r1 : lsr : lsr : lsr : lsr : lsr
    move r1, r0
    and r3 : sub r4
    lms r6, (!V_FX_P1)
    mult r6
    with r5 : add r0

    from r1 : lsr : lsr : lsr : lsr : lsr
    and r3 : sub r4
    lms r6, (!V_FX_P2)
    mult r6
    add r5                          ; R0 = dot

    ; 4-band threshold selection: <-192 Deep(+0), <32 Mid(+$100), >=256 Hi(+$200), else Base
    iwt r3, #-192
    cmp r3
    blt .rel_deep : nop
    ibt r3, #32
    cmp r3
    blt .rel_mid : nop
    iwt r3, #256
    cmp r3
    bge .rel_hi : nop
    bra .rel_store : nop

.rel_deep:
    ibt r4, #$00
    bra .rel_lookup : nop
.rel_mid:
    iwt r4, #$0100
    bra .rel_lookup : nop
.rel_hi:
    iwt r4, #$0200
.rel_lookup:
    ibt r0, #!LUT_BANK
    romb
    lms r0, (!V_FX_P3)
    add r4
    to r3 : from r11 : lob          ; R3 = color_idx
    to r14 : add r3
    getb                            ; R0 = remapped color_idx
    move r3, r0
    iwt r1, #$FF00
    from r11 : and r1
    or r3
    move r11, r0

.rel_store:
    from r11 : stw (r2) : inc r2 : inc r2
    lms r0, (!V_SPLAT_IDX)
    to r3 : and #15
    from r3 : stw (r2) : inc r2 : inc r2
    sms (!V_VFX_PTR), r2
    inc r0
    sms (!V_SPLAT_IDX), r0
    dec r12
    beq .rel_done : nop
    iwt r15, #.rel_loop : nop

.rel_done:
    iwt r15, #GsuXformSram : nop

GsuBlock3End:
assert pc() <= $018800, "GSU Cache Block 3 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 4 ($01:8800 .. <= $01:89FF): VFX Mode 2 — TWIST
; 3D tornado helix: ang = fmult(y, twist_amp) & 255; rotate (x, z) by ang
; ============================================================================
org $018800

GsuVfxTwist:
    cache
    ibt r0, #!LUT_BANK
    romb

    ; twist_amp = fmult(SIN_LUT[phase & 255], 960)
    lms r0, (!V_VFX_PHASE)
    lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    iwt r6, #960
    fmult
    sms (!V_FX_P0), r0      ; twist_amp

    lms r12, (!V_NSPLATS)
    sms (!V_VFX_NACT), r12
    moves r12, r12
    bne .tw_loop : nop
    iwt r15, #GsuXformSram : nop

.tw_loop:
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLCUR)
    to r7 : getb : inc r14 : with r7 : getbh : inc r14  ; x
    to r8 : getb : inc r14 : with r8 : getbh : inc r14  ; y
    to r9 : getb : inc r14 : with r9 : getbh : inc r14  ; z
    to r10 : getb : inc r14 : with r10 : getbh : inc r14 ; rad
    to r11 : getb : inc r14 : with r11 : getbh : inc r14 ; col_op
    inc r14 : inc r14
    sms (!V_SPLCUR), r14

    ; ang = fmult(y, twist_amp) & 255
    lms r6, (!V_FX_P0)
    from r8 : fmult
    lob
    move r1, r0             ; R1 = ang (0..255)

    ibt r0, #!LUT_BANK
    romb
    from r1 : add r1
    move r14, r0
    to r4 : getb : inc r14 : with r4 : getbh    ; R4 = st = SIN_LUT[ang]

    ibt r3, #64
    from r1 : add r3 : lob : add r0
    move r14, r0
    to r5 : getb : inc r14 : with r5 : getbh    ; R5 = ct = COS_LUT[ang]

    ; x_new = fmult_rol(x, ct) + fmult_rol(z, st) -> R3
    move r6, r5
    from r7 : fmult : rol : move r3, r0
    move r6, r4
    from r9 : fmult : rol
    with r3 : add r0

    ; z_new = fmult_rol(z, ct) - fmult_rol(x, st) -> R9
    move r6, r5
    from r9 : fmult : rol : move r1, r0
    move r6, r4
    from r7 : fmult : rol
    from r1 : sub r0
    move r9, r0
    move r7, r3

    ; Store 6 words to !VFX_BUF
    lms r2, (!V_VFX_PTR)
    from r7  : stw (r2) : inc r2 : inc r2
    from r8  : stw (r2) : inc r2 : inc r2
    from r9  : stw (r2) : inc r2 : inc r2
    from r10 : stw (r2) : inc r2 : inc r2
    from r11 : stw (r2) : inc r2 : inc r2
    lms r0, (!V_SPLAT_IDX)
    to r3 : and #15
    from r3  : stw (r2) : inc r2 : inc r2
    sms (!V_VFX_PTR), r2
    inc r0
    sms (!V_SPLAT_IDX), r0
    dec r12
    beq .tw_done : nop
    iwt r15, #.tw_loop : nop

.tw_done:
    iwt r15, #GsuXformSram : nop

GsuBlock4End:
assert pc() <= $018A00, "GSU Cache Block 4 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 5 ($01:8A00 .. <= $01:8BFF): VFX Mode 3 — WOBBLE
; 3D jelly wave on (x, y) + breathing radius_q13
; ============================================================================
org $018A00

GsuVfxWobble:
    cache
    ibt r0, #!LUT_BANK
    romb

    lms r0, (!V_VFX_PHASE)
    lob
    sms (!V_FX_P0), r0      ; phase1
    add r0 : lob
    sms (!V_FX_P1), r0      ; phase2 = (phase << 1) & 255
    add r0
    move r14, r0
    getb : inc r14 : getbh
    sms (!V_FX_P2), r0      ; rad_k = SIN_LUT[phase2]

    lms r12, (!V_NSPLATS)
    sms (!V_VFX_NACT), r12
    moves r12, r12
    bne .wb_loop : nop
    iwt r15, #GsuXformSram : nop

.wb_loop:
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLCUR)
    to r7 : getb : inc r14 : with r7 : getbh : inc r14   ; x
    to r8 : getb : inc r14 : with r8 : getbh : inc r14   ; y
    to r9 : getb : inc r14 : with r9 : getbh : inc r14   ; z
    to r10 : getb : inc r14 : with r10 : getbh : inc r14 ; rad
    to r11 : getb : inc r14 : with r11 : getbh : inc r14 ; col_op
    inc r14 : inc r14
    sms (!V_SPLCUR), r14

    ibt r0, #!LUT_BANK
    romb

    ; dx = fmult(SIN_LUT[(((y << 2) >> 8) + phase1) & 255], 5600)
    from r8 : add r8 : add r0 : hib
    lms r3, (!V_FX_P0)
    add r3 : lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    iwt r6, #5600
    fmult
    move r4, r0             ; R4 = dx

    ; dy = fmult(SIN_LUT[(((x << 2) >> 8) + phase2) & 255], 4000)
    from r7 : add r7 : add r0 : hib
    lms r3, (!V_FX_P1)
    add r3 : lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    iwt r6, #4000
    fmult
    with r8 : add r0        ; y_new = y + dy
    with r7 : add r4        ; x_new = x + dx

    ; rad_new = rad + fmult(rad, rad_k)
    lms r6, (!V_FX_P2)
    from r10 : fmult
    with r10 : add r0

    ; Store 6 words to !VFX_BUF
    lms r2, (!V_VFX_PTR)
    from r7  : stw (r2) : inc r2 : inc r2
    from r8  : stw (r2) : inc r2 : inc r2
    from r9  : stw (r2) : inc r2 : inc r2
    from r10 : stw (r2) : inc r2 : inc r2
    from r11 : stw (r2) : inc r2 : inc r2
    lms r0, (!V_SPLAT_IDX)
    to r3 : and #15
    from r3  : stw (r2) : inc r2 : inc r2
    sms (!V_VFX_PTR), r2
    inc r0
    sms (!V_SPLAT_IDX), r0
    dec r12
    beq .wb_done : nop
    iwt r15, #.wb_loop : nop

.wb_done:
    iwt r15, #GsuXformSram : nop

GsuBlock5End:
assert pc() <= $018C00, "GSU Cache Block 5 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 6 ($01:8C00 .. <= $01:8DFF): VFX Mode 4 — SHATTER
; Radial explosion + helical swirl + per-splat scatter + shard shrink
; ============================================================================
org $018C00

GsuVfxShatter:
    cache
    ibt r0, #!LUT_BANK
    romb

    ; env = (32767 - COS_LUT[phase & 255]) >> 1 (logical shift right!)
    lms r0, (!V_VFX_PHASE)
    ibt r3, #64
    add r3 : lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    move r3, r0
    iwt r0, #32767
    sub r3
    lsr                     ; R0 = env (0..32767)
    sms (!V_FX_P0), r0      ; env (also k_swirl)
    move r3, r0
    lsr : lsr               ; env >> 2
    from r3 : sub r0
    sms (!V_FX_P1), r0      ; k_rad = env - (env >> 2)

    lms r12, (!V_NSPLATS)
    sms (!V_VFX_NACT), r12
    moves r12, r12
    bne .sh_loop : nop
    iwt r15, #GsuXformSram : nop

.sh_loop:
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLCUR)
    to r7 : getb : inc r14 : with r7 : getbh : inc r14   ; x
    to r8 : getb : inc r14 : with r8 : getbh : inc r14   ; y
    to r9 : getb : inc r14 : with r9 : getbh : inc r14   ; z
    to r10 : getb : inc r14 : with r10 : getbh : inc r14 ; rad
    to r11 : getb : inc r14 : with r11 : getbh : inc r14 ; col_op
    inc r14 : inc r14
    sms (!V_SPLCUR), r14

    ; Radial expansion using k_rad -> (R3=x', R4=y', R5=z')
    lms r6, (!V_FX_P1)
    from r7 : fmult : rol : add r7 : move r3, r0
    from r8 : fmult : rol : add r8 : move r4, r0
    from r9 : fmult : rol : add r9 : move r5, r0

    ; Vortex swirl + shard shrink + scatter using env in R6!
    lms r6, (!V_FX_P0)
    from r9 : fmult : with r3 : add r0      ; x' += fmult(z, env)
    from r7 : fmult : from r5 : sub r0 : move r5, r0 ; z' -= fmult(x, env)
    from r10 : fmult : from r10 : sub r0 : move r10, r0 ; rad -= fmult(rad, env)

    ; jx = ((idx & 15) - 8) << 9 ; x' += fmult(jx, env)
    lms r1, (!V_SPLAT_IDX)
    ibt r2, #8
    from r1 : and #15 : sub r2 : lob : swap : add r0
    fmult
    with r3 : add r0

    ; jy = (((idx >> 4) & 15) - 8) << 9 ; y' += fmult(jy, env)
    from r1 : lsr : lsr : lsr : lsr : and #15 : sub r2 : lob : swap : add r0
    fmult
    with r4 : add r0

    ; Store 6 words to !VFX_BUF
    lms r2, (!V_VFX_PTR)
    from r3  : stw (r2) : inc r2 : inc r2
    from r4  : stw (r2) : inc r2 : inc r2
    from r5  : stw (r2) : inc r2 : inc r2
    from r10 : stw (r2) : inc r2 : inc r2
    from r11 : stw (r2) : inc r2 : inc r2
    from r1  : and #15 : stw (r2) : inc r2 : inc r2
    sms (!V_VFX_PTR), r2
    inc r1
    sms (!V_SPLAT_IDX), r1
    dec r12
    beq .sh_done : nop
    iwt r15, #.sh_loop : nop

.sh_done:
    iwt r15, #GsuXformSram : nop

GsuBlock6End:
assert pc() <= $018E00, "GSU Cache Block 6 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 7 ($01:8E00 .. <= $01:8FFF): VFX Mode 5 — SLICE
; Animated MRI Y-clipping plane + glowing white/gold laser cut edge
; ============================================================================
org $018E00

GsuVfxSlice:
    cache
    ibt r0, #!LUT_BANK
    romb

    ; cut_y = fmult(COS_LUT[phase & 255], 24000)
    lms r0, (!V_VFX_PHASE)
    ibt r3, #64
    add r3 : lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    iwt r6, #24000
    fmult
    sms (!V_FX_P0), r0      ; cut_y

    ibt r0, #0
    sms (!V_VFX_NACT), r0

    lms r12, (!V_NSPLATS)
    moves r12, r12
    bne .sl_start : nop
    iwt r15, #GsuXformSram : nop

.sl_start:
    ; Set ROMBR = !V_SPLBANK once for entire SLICE pass!
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLCUR)
    lms r2, (!V_VFX_PTR)
    lms r5, (!V_FX_P0)      ; R5 = cut_y
    ibt r1, #0              ; R1 = splat_idx
    ibt r6, #0              ; R6 = n_active

.sl_loop:
    to r7 : getb : inc r14 : with r7 : getbh : inc r14   ; x
    to r8 : getb : inc r14 : with r8 : getbh : inc r14   ; y
    to r9 : getb : inc r14 : with r9 : getbh : inc r14   ; z
    to r10 : getb : inc r14 : with r10 : getbh : inc r14 ; rad
    to r11 : getb : inc r14 : with r11 : getbh : inc r14 ; col_op
    inc r14 : inc r14

    ; diff = cut_y - y
    from r5 : sub r8
    bmi .sl_skip : nop

    iwt r3, #1024
    cmp r3
    blt .sl_white : nop
    iwt r3, #2304
    cmp r3
    blt .sl_gold : nop
    bra .sl_emit : nop

.sl_white:
    iwt r11, #$4001         ; color=1 (white), opacity=64
    bra .sl_emit : nop
.sl_gold:
    iwt r11, #$4002         ; color=2 (gold), opacity=64
.sl_emit:
    from r7  : stw (r2) : inc r2 : inc r2
    from r8  : stw (r2) : inc r2 : inc r2
    from r9  : stw (r2) : inc r2 : inc r2
    from r10 : stw (r2) : inc r2 : inc r2
    from r11 : stw (r2) : inc r2 : inc r2
    from r1  : and #15 : stw (r2) : inc r2 : inc r2
    inc r6

.sl_skip:
    inc r1
    dec r12
    beq .sl_done : nop
    iwt r15, #.sl_loop : nop

.sl_done:
    sms (!V_VFX_NACT), r6
    iwt r15, #GsuXformSram : nop

GsuBlock7End:
assert pc() <= $019000, "GSU Cache Block 7 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 8 ($01:9000 .. <= $01:91FF): VFX Mode 6 — MORPH
; 3D Particle Scene Morph (Scene A <-> Scene B) + Mid-Flight Swirl + Stardust
; ============================================================================
org $019000

GsuVfxMorph:
    cache
    ibt r0, #!LUT_BANK
    romb

    ; arc_k = SIN_LUT[phase] >> 1 (arithmetic shift!)
    lms r1, (!V_VFX_PHASE)
    from r1 : lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    asr
    sms (!V_FX_P2), r0      ; arc_k

    ; t_q15 = (32767 - COS_LUT[phase]) >> 1 (logical shift!)
    ibt r3, #64
    from r1 : add r3 : lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    move r3, r0
    iwt r0, #32767 : sub r3 : lsr
    sms (!V_FX_P0), r0      ; t_q15

    ; u = t_q15 >> 7 = (t_q15 << 1) >> 8
    add r0 : hib
    sms (!V_FX_P1), r0      ; u (0..255)

    ; use_b = 1 if u >= 128 else 0
    move r3, r0
    ibt r4, #0
    iwt r1, #128
    from r3 : cmp r1 : blt .m_nob : nop
    ibt r4, #1
.m_nob:
    sms (!V_FX_P3), r4      ; use_b

    ; flash = 1 if 116 <= u <= 139 else 0
    ibt r4, #0
    ibt r1, #116
    from r3 : cmp r1 : blt .m_nofl : nop
    iwt r1, #140
    from r3 : cmp r1 : bge .m_nofl : nop
    ibt r4, #1
.m_nofl:
    sms (!V_FX_P4), r4      ; flash

    ; N_M = max(N_A, N_B)
    lms r0, (!V_NSPLATS)
    lms r1, (!V_NSPLATS_B)
    sms (!V_CNTA), r0
    sms (!V_CNTB), r1
    cmp r1 : bge .m_use_na : nop
    move r0, r1
.m_use_na:
    sms (!V_VFX_NACT), r0
    move r12, r0
    lms r0, (!V_SPLOFF_B)
    sms (!V_SPLCUR_B), r0
    moves r12, r12
    bne .m_loop : nop
    iwt r15, #GsuXformSram : nop

.m_loop:
    ; Load Scene A splat -> R7=xA, R8=yA, R9=zA, R10=radA, R11=colOpA
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLCUR)
    to r7 : getb : inc r14 : with r7 : getbh : inc r14
    to r8 : getb : inc r14 : with r8 : getbh : inc r14
    to r9 : getb : inc r14 : with r9 : getbh : inc r14
    to r10 : getb : inc r14 : with r10 : getbh : inc r14
    to r11 : getb : inc r14 : with r11 : getbh : inc r14
    inc r14 : inc r14
    lms r0, (!V_CNTA) : dec r0 : bne .m_ca_ok : nop
    lms r0, (!V_NSPLATS)
    lms r14, (!V_SPLOFF)
.m_ca_ok:
    sms (!V_CNTA), r0
    sms (!V_SPLCUR), r14

    ; Load Scene B splat & lerp in-place with R6 = t_q15!
    lms r0, (!V_SPLBANK_B)
    romb
    lms r14, (!V_SPLCUR_B)
    lms r6, (!V_FX_P0)
    getb : inc r14 : getbh : inc r14 : sub r7  : fmult : rol : with r7  : add r0
    getb : inc r14 : getbh : inc r14 : sub r8  : fmult : rol : with r8  : add r0
    getb : inc r14 : getbh : inc r14 : sub r9  : fmult : rol : with r9  : add r0
    getb : inc r14 : getbh : inc r14 : sub r10 : fmult : rol : with r10 : add r0
    to r4 : getb : inc r14 : with r4 : getbh : inc r14
    inc r14 : inc r14
    lms r0, (!V_CNTB) : dec r0 : bne .m_cb_ok : nop
    lms r0, (!V_NSPLATS_B)
    lms r14, (!V_SPLOFF_B)
.m_cb_ok:
    sms (!V_CNTB), r0
    sms (!V_SPLCUR_B), r14

    ; Mid-flight swirl: x_new = xm + fmult(zm, arc_k), z_new = zm - fmult(xm, arc_k)
    lms r6, (!V_FX_P2)
    from r9 : fmult : add r7 : move r5, r0
    from r7 : fmult : from r9 : sub r0 : move r9, r0
    move r7, r5

    ; Pick Scene B col_op if use_b != 0
    lms r0, (!V_FX_P3)
    moves r0, r0 : beq .m_col_a : nop
    move r11, r4
.m_col_a:

    ; Optional golden stardust flash around midpoint
    lms r0, (!V_FX_P4)
    moves r0, r0 : beq .m_emit : nop
    lms r0, (!V_SPLAT_IDX)
    lms r1, (!V_FX_P1)
    add r1 : and #3
    beq .m_fl_w : nop
    dec r0 : bne .m_emit : nop
    iwt r11, #$4002 : bra .m_emit : nop
.m_fl_w:
    iwt r11, #$4001

.m_emit:
    lms r2, (!V_VFX_PTR)
    from r7  : stw (r2) : inc r2 : inc r2
    from r8  : stw (r2) : inc r2 : inc r2
    from r9  : stw (r2) : inc r2 : inc r2
    from r10 : stw (r2) : inc r2 : inc r2
    from r11 : stw (r2) : inc r2 : inc r2
    lms r0, (!V_SPLAT_IDX)
    to r3 : and #15
    from r3  : stw (r2) : inc r2 : inc r2
    sms (!V_VFX_PTR), r2
    inc r0
    sms (!V_SPLAT_IDX), r0
    dec r12
    beq .m_done : nop
    iwt r15, #.m_loop : nop

.m_done:
    iwt r15, #GsuXformSram : nop

GsuBlock8End:
assert pc() <= $019200, "GSU Cache Block 8 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 9 ($01:9200 .. <= $01:93FF): Transform/Project/Sort from SRAM !VFX_BUF
; ============================================================================
org $019200

GsuXformSram:
    cache
    ibt r0, #!LUT_BANK
    romb                    ; stays $41 for ENTIRE loop (zero ROMBR switching!)
    iwt r0, #!VFX_BUF
    sms (!V_VFX_PTR), r0

    lms r12, (!V_VFX_NACT)
    moves r12, r12
    bne .xs_loop : nop
    iwt r15, #GsuRasterize : nop

.xs_loop:
    lms r3, (!V_VFX_PTR)
    to r7  : ldw (r3) : inc r3 : inc r3  ; x
    to r8  : ldw (r3) : inc r3 : inc r3  ; y
    to r9  : ldw (r3) : inc r3 : inc r3  ; z
    ldw (r3) : inc r3 : inc r3 : sms (!V_SPLAT_RAD), r0
    ldw (r3) : inc r3 : inc r3 : sms (!V_COL_OP), r0
    ldw (r3) : inc r3 : inc r3 : sms (!V_SPLAT_IDX), r0
    sms (!V_VFX_PTR), r3

    ; vz_rel = fmult(x,R20) + fmult(y,R21) + fmult(z,R22) + (cam_dist-8192)
    lms r6, (!V_R20)
    from r7 : to r3 : fmult
    lms r6, (!V_R21)
    from r8 : fmult : with r3 : add r0
    lms r6, (!V_R22)
    from r9 : fmult : with r3 : add r0
    lms r0, (!V_CAM_REL)
    add r3
    bpl .xs_z_ok : nop
    iwt r15, #.xs_next : nop
.xs_z_ok:
    add r0 : hib
    sms (!V_ZIDX), r0

    ; inv_z = INV_Z_LUT[z_idx] (ROMBR already $41!)
    add r0
    iwt r4, #!INV_Z_LUT
    to r14 : add r4
    to r4 : getb : inc r14
    with r4 : getbh

    ; r_px = clamp(fmult(radius_q13, inv_z), 1, 15) -> R5
    move r6, r4
    lms r0, (!V_SPLAT_RAD)
    fmult
    ibt r3, #1 : cmp r3 : bge .xs_rmin : nop
    ibt r0, #1
.xs_rmin:
    ibt r3, #15 : cmp r3 : blt .xs_rmax : nop
    ibt r0, #15
.xs_rmax:
    move r5, r0

    ; vx = fmult(x,R00) + fmult(z,R02); sx = 80 + fmult(vx, inv_z)
    lms r6, (!V_R00) : from r7 : to r3 : fmult
    lms r6, (!V_R02) : from r9 : fmult : with r3 : add r0
    move r6, r4 : from r3 : fmult
    ibt r3, #80 : add r3
    to r3 : add r5 : bpl .xs_xlo : nop
    iwt r15, #.xs_next : nop
.xs_xlo:
    to r3 : sub r5 : iwt r1, #160 : from r3 : cmp r1 : blt .xs_xhi : nop
    iwt r15, #.xs_next : nop
.xs_xhi:
    ibt r3, #16 : add r3
    sms (!V_SX_BIAS), r0

    ; vy = fmult(x,R10) + fmult(y,R11) + fmult(z,R12); sy = 64 - fmult(vy, inv_z)
    lms r6, (!V_R10) : from r7 : to r3 : fmult
    lms r6, (!V_R11) : from r8 : fmult : with r3 : add r0
    lms r6, (!V_R12) : from r9 : fmult : with r3 : add r0
    move r6, r4 : from r3 : fmult
    ibt r3, #64 : from r3 : sub r0
    to r3 : add r5 : bmi .xs_next : nop
    to r3 : sub r5 : iwt r1, #128 : from r3 : cmp r1 : bge .xs_next : nop
    ibt r3, #16 : add r3

    ; Emit 8B projected splat record & push LIFO onto BUCKET_HEAD[z_idx]
    lms r3, (!V_PROJ_PTR)
    move r11, r3

    swap : lms r1, (!V_SX_BIAS) : or r1
    stw (r3) : inc r3 : inc r3

    lms r0, (!V_COL_OP) : move r4, r0
    swap : iwt r1, #$FF00 : and r1 : or r5
    stw (r3) : inc r3 : inc r3

    lms r0, (!V_SPLAT_IDX) : and #15 : swap
    to r1 : from r4 : hib : or r1
    stw (r3) : inc r3 : inc r3

    lms r0, (!V_ZIDX) : add r0
    iwt r1, #!BUCKET_HEAD : to r4 : add r1
    ldw (r4)
    stw (r3) : inc r3 : inc r3
    from r11 : stw (r4)

    sms (!V_PROJ_PTR), r3
    lms r0, (!V_VISCNT) : inc r0 : sms (!V_VISCNT), r0

.xs_next:
    dec r12
    beq .xs_done : nop
    iwt r15, #.xs_loop : nop

.xs_done:
    iwt r15, #GsuRasterize : nop

GsuBlock9End:
assert pc() <= $019400, "GSU Cache Block 9 exceeded 512 bytes!"
