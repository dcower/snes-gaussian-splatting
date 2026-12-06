; ============================================================================
; SNES SuperFX (GSU-2 @ 21.47 MHz) Real-Time 3D Gaussian Splatting Engine
; with 6 Real-Time Programmable 3DGS VFX Geometry Shaders (VFX_SPEC.md v1)
; ============================================================================
; Every GSU-2 code block is strictly <= 512 bytes (100% I-cache resident!):
;   - Block 0 ($01:8000): GsuMain       — Init, One-Time INV_Z Copy, Dirty Clear, Cam R, Dispatch
;   - Block 1 ($01:8200): GsuTransform  — Zero-ROMBR Linear-Stream FX:OFF Transform & Bounds
;   - Block 2 ($01:8400): GsuRasterize  — THRESH_LUT + 3-Zone Row-Span + Zero-Waste Gaussian Rasterizer
;   - Block 3 ($01:8600): GsuVfxRelight — 5-5-5 Normal Unpack + Orbiting 3D Light + LIGHT_REMAP
;   - Block 4 ($01:8800): GsuVfxTwist   — 3D Tornado Helix Twist via SIN_LUT + FMULT;ROL
;   - Block 5 ($01:8A00): GsuVfxWobble  — 3D Jelly Wave + Organic Breathing Scale
;   - Block 6 ($01:8C00): GsuVfxShatter — Radial Explosion + Helical Swirl + Shard Shrink
;   - Block 7 ($01:8E00): GsuVfxSlice   — Hologram MRI Y-Clip Plane + White/Gold Laser Edge
;   - Block 8 ($01:9000): GsuVfxMorph   — Natural-Color 3D Particle Scene Morph (A <-> B)
;   - Block 9 ($01:9200): GsuXformSram  — Transform/Project/Sort/Bounds from SRAM !VFX_BUF
;   - Block 10 ($01:9400): GsuFinalize  — Dirty-Tile Bounds Finalizer + Point-Cloud Rasterizer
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

; ---- Zero-Quality-Loss Speedup State ($70:0090..$70:00BF) ----
!V_INVZ_RDY  = $0090    ; 1 once INV_Z_LUT (512B) is copied into SRAM !INV_Z_SRAM
!V_MIN_Z     = $0092    ; prev/cur min occupied depth bucket (0..255)
!V_MAX_Z     = $0094    ; prev/cur max occupied depth bucket (0..255)
!V_MIN_TX    = $0096    ; prev/cur min dirty tile column (0..19; 20 if empty)
!V_MAX_TX    = $0098    ; prev/cur max dirty tile column (0..19; -1 if empty)
!V_MIN_TY    = $009A    ; prev/cur min dirty tile row (0..15; 16 if empty)
!V_MAX_TY    = $009C    ; prev/cur max dirty tile row (0..15; -1 if empty)
!V_X_MM      = $009E    ; packed (max_x+32)<<8 | (min_x+32), init $00FF
!V_Y_MM      = $00A0    ; packed (max_y+32)<<8 | (min_y+32), init $00FF
!V_Z_MM      = $00A2    ; packed (max_z)<<8 | (min_z), init $00FF
!V_TH_BX     = $00A6    ; !THRESH_LUT + (op << 5) + bx_off
!V_SPAN_EN   = $00A8    ; 1 iff r_px >= 2 and unclipped X (enables SPAN_PACKED)
!V_TH_OP     = $00AA    ; !THRESH_LUT + (op << 5)
!V_SX        = $00AC    ; temp sx during GsuTransform/GsuXformSram
!V_TH_ROW    = $00AE    ; !THRESH_LUT + (op << 5) + (bayer_row << 3)
!V_ROW_ID    = $00B0    ; current (r, dy) row_id in 0..254
!V_WL        = $00B2    ; symmetric left/right dither width for 3-zone solid row
!V_G_RIGHT   = $00B4    ; gauss row offset for Zone 3 right dither
!V_SOLID_W   = $00BA    ; solid core pixel count (2*k - 1 >= 3)
!V_END_BKT   = $00BE    ; min_z * 2 stop bound for bucket walk
!V_MORPH_RA  = $00C0    ; MORPH_REMAP_A[scene] addr in Bank $41 ($6800 + scene<<8)
!V_MORPH_RB  = $00C2    ; MORPH_REMAP_B[scene] addr in Bank $41 ($6C00 + scene<<8)

!BUCKET_HEAD = $0200    ; 256 x u16 ($0200..$03FF)
!FB_BASE     = $0400    ; SCBR=$01: 160x128 8bpp = 20,480B ($0400..$53FF)
!PROJ_BASE   = $5400    ; up to 2048 x 8B ($5400..$93FF)
!VFX_BUF     = $9400    ; up to 2048 x 12B ($9400..$F3FF)
!INV_Z_SRAM  = $F400    ; 256 x i16 SRAM copy of INV_Z_LUT ($F400..$F5FF)

; ---- ROM Bank $41 LUT offsets ----
!LUT_BANK    = $41
!SIN_LUT     = $0000    ; 256 x i16
!INV_Z_LUT   = $0200    ; 256 x i16
!GAUSS_OFF   = $0400    ; 16 x u16
!BAYER_ROM   = $0420    ; 32B duplicated Bayer4x4
!LIGHT_REMAP = $2000    ; 4 x 1024B per-scene (3x256B + 256B pad)
!THRESH_LUT  = $3000    ; 65 x 32B pre-divided THRESH_BAYER_DUP (byte 7 = s_band)
!R_META_OFF  = $3820    ; 16 x 4B: (gauss_off:u16, row_id_off:u16) for r=1..15
!SPAN_PACKED = $4000    ; 22 x 256B: (k << 4) | nz_pad per (s_band=0..21, row_id)
!MORPH_REMAP_A = $6800  ; 4 x 256B Scene A -> PAL_MORPH[4..129]
!MORPH_REMAP_B = $6C00  ; 4 x 256B Scene B -> PAL_MORPH[130..255]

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

    ; 1. One-time copy of INV_Z_LUT (512B) from $41:0200 -> Cart SRAM $70:F400!
    lms r0, (!V_INVZ_RDY)
    moves r0, r0
    bne .invz_ready : nop
    iwt r14, #!INV_Z_LUT
    iwt r3, #!INV_Z_SRAM
    iwt r12, #256
    move r13, r15
.copy_invz:
    getb : inc r14 : getbh : inc r14
    stw (r3) : inc r3 : inc r3
    loop : nop
    ibt r0, #1
    sms (!V_INVZ_RDY), r0
.invz_ready:

    ; 2. Dirty 2D tile-box clear of framebuffer ([V_MIN_TX..V_MAX_TX] x [V_MIN_TY..V_MAX_TY])
    lms r1, (!V_MIN_TX)
    lms r2, (!V_MAX_TX)
    from r2 : sub r1
    bmi .clr_fb_done : nop
    inc r0
    move r4, r0             ; R4 = num_cols (1..20)

    lms r5, (!V_MIN_TY)
    lms r6, (!V_MAX_TY)
    from r6 : sub r5
    bmi .clr_fb_done : nop
    inc r0
    add r0 : add r0 : add r0
    move r7, r0             ; R7 = num_rows * 8 (each iter clears 8 bytes = 4 words)

    from r5 : add r5 : add r0 : add r0 : add r0 : add r0 : add r0
    move r5, r0             ; R5 = min_ty * 64
    from r1 : lob : swap : add r0 : add r0 ; min_tx * 1024
    iwt r3, #!FB_BASE
    add r3 : add r5
    move r8, r0             ; R8 = start column ptr
    iwt r9, #$0400          ; R9 = column stride (+1024B)
    ibt r0, #$00
.clr_col_lp:
    move r3, r8
    move r12, r7
    move r13, r15
.clr_fb:
    stw (r3) : inc r3 : inc r3
    stw (r3) : inc r3 : inc r3
    stw (r3) : inc r3 : inc r3
    stw (r3) : inc r3 : inc r3
    loop : nop
    with r8 : add r9
    dec r4
    bne .clr_col_lp : nop
.clr_fb_done:

    ; 3. Clear ONLY previously occupied BUCKET_HEAD[V_MIN_Z..V_MAX_Z] to $FFFF!
    lms r1, (!V_MIN_Z)
    lms r2, (!V_MAX_Z)
    from r2 : sub r1
    bmi .clr_bkt_done : nop
    inc r0
    move r12, r0
    from r1 : add r1
    iwt r3, #!BUCKET_HEAD
    to r3 : add r3
    ibt r0, #$FF            ; sign-extended to $FFFF!
    move r13, r15
.clr_bkt:
    stw (r3) : inc r3 : inc r3
    loop : nop
.clr_bkt_done:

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
    sms (!V_SOLID_W), r0
    iwt r0, #$00FF
    sms (!V_X_MM), r0
    sms (!V_Y_MM), r0
    sms (!V_Z_MM), r0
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
; CACHE BLOCK 1 ($01:8200 .. <= $01:83FF): Zero-ROMBR Linear-Stream FX:OFF
; Transform, Project, Dirty-Bounds & Radix Bucket Sort (0.000000 MAE!)
; ============================================================================
org $018200

GsuTransform:
    cache
    lms r12, (!V_NSPLATS)
    moves r12, r12
    bne .xform_go : nop
    iwt r15, #GsuFinalize : nop

.xform_go:
    ; Set ROMBR = SPLBANK, R14 = SPLOFF, R11 = PROJ_BASE, R13 = splat_idx ONCE!
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLOFF)
    iwt r11, #!PROJ_BASE    ; R11 = proj_ptr (LIVE across entire loop!)
    ibt r13, #0             ; R13 = splat_idx (LIVE across entire loop!)

.xform_loop:
    to r7 : getb : inc r14
    with r7 : getbh : inc r14
    to r8 : getb : inc r14
    with r8 : getbh : inc r14
    to r9 : getb : inc r14
    with r9 : getbh : inc r14
    to r10 : getb : inc r14
    with r10 : getbh : inc r14 ; R10 = radius_q13, R14 now at col_op (byte 8)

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
    bpl .z_near_ok : nop
    iwt r15, #.xform_cull : nop
.z_near_ok:

    add r0
    hib
    ; Pack z_idx into R13_hi (R13_lo = splat_idx & 15) — ZERO V_ZIDX SRAM!
    move r6, r0
    swap : with r13 : and #15 : to r13 : or r13

    ; Read inv_z directly from SRAM !INV_Z_SRAM (ZERO ROMBR switch, R14 untouched!)
    from r6 : add r6
    iwt r4, #!INV_Z_SRAM
    to r4 : add r4
    to r4 : ldw (r4)

    move r6, r4
    from r10 : fmult
    ibt r3, #1 : cmp r3 : bge .r_min_ok : nop
    ibt r0, #1
.r_min_ok:
    ibt r3, #15 : cmp r3 : blt .r_max_ok : nop
    ibt r0, #15
.r_max_ok:
    move r5, r0

    lms r6, (!V_R00) : from r7 : to r3 : fmult
    lms r6, (!V_R02) : from r9 : fmult : with r3 : add r0
    move r6, r4 : from r3 : fmult
    ibt r3, #80 : add r3
    to r3 : add r5 : bpl .x_lo_ok : nop
    iwt r15, #.xform_cull : nop
.x_lo_ok:
    to r3 : sub r5 : iwt r1, #160 : from r3 : cmp r1 : blt .x_hi_ok : nop
    iwt r15, #.xform_cull : nop
.x_hi_ok:
    move r2, r0             ; R2 = sx (LIVE, ZERO V_SX SRAM!)

    lms r6, (!V_R10) : from r7 : to r3 : fmult
    lms r6, (!V_R11) : from r8 : fmult : with r3 : add r0
    lms r6, (!V_R12) : from r9 : fmult : with r3 : add r0
    move r6, r4 : from r3 : fmult
    ibt r3, #64 : from r3 : sub r0
    to r3 : add r5 : bpl .y_lo_ok : nop
    iwt r15, #.xform_cull : nop
.y_lo_ok:
    to r3 : sub r5 : iwt r1, #128 : from r3 : cmp r1 : blt .y_hi_ok : nop
    iwt r15, #.xform_cull : nop
.y_hi_ok:
    move r10, r0            ; R10 = sy

    ; Packed dirty bounds (1 LMS per axis -> 3 LMS instead of 6!):
    ibt r3, #32
    lms r4, (!V_X_MM)
    from r2 : add r3 : move r6, r0  ; R6 = sx + 32
    sub r5 : from r4 : to r1 : lob : cmp r1 : bge .nx0 : nop
    move r1, r0 : from r4 : hib : swap : to r4 : or r1 : sms (!V_X_MM), r4
.nx0:
    from r6 : add r5 : from r4 : to r1 : hib : cmp r1 : blt .nx1 : nop
    swap : move r1, r0 : from r4 : lob : to r4 : or r1 : sms (!V_X_MM), r4
.nx1:
    lms r4, (!V_Y_MM)
    from r10 : add r3 : move r6, r0 ; R6 = sy + 32
    sub r5 : from r4 : to r1 : lob : cmp r1 : bge .ny0 : nop
    move r1, r0 : from r4 : hib : swap : to r4 : or r1 : sms (!V_Y_MM), r4
.ny0:
    from r6 : add r5 : from r4 : to r1 : hib : cmp r1 : blt .ny1 : nop
    swap : move r1, r0 : from r4 : lob : to r4 : or r1 : sms (!V_Y_MM), r4
.ny1:
    from r13 : to r6 : hib
    lms r4, (!V_Z_MM)
    from r4 : to r1 : lob : from r6 : cmp r1 : bge .nz0 : nop
    from r4 : hib : swap : to r4 : or r6 : sms (!V_Z_MM), r4
.nz0:
    from r4 : to r1 : hib : from r6 : cmp r1 : blt .nz1 : nop
    from r6 : swap : move r1, r0 : from r4 : lob : to r4 : or r1 : sms (!V_Z_MM), r4
.nz1:

    ; Emit 8B projected splat record at R11 & push LIFO onto BUCKET_HEAD[z_idx]
    move r3, r11

    ibt r1, #16
    from r10 : add r1 : swap
    with r2 : add r1
    or r2
    stw (r3) : inc r3 : inc r3

    ; Read col_op straight from ROM R14 (ZERO V_COL_OP SRAM!) & skip 2 normal bytes
    getb : inc r14 : getbh : inc r14 : inc r14 : inc r14
    move r4, r0
    swap : iwt r1, #$FF00 : and r1 : or r5
    stw (r3) : inc r3 : inc r3

    from r13 : and #15 : swap
    to r1 : from r4 : hib : or r1
    stw (r3) : inc r3 : inc r3

    from r6 : add r6
    iwt r1, #!BUCKET_HEAD : to r4 : add r1
    ldw (r4)
    stw (r3) : inc r3 : inc r3
    from r11 : stw (r4)
    move r11, r3
    bra .xform_next : nop

.xform_cull:
    with r14 : add #4       ; skip col_op + norm bytes for culled splat
.xform_next:
    inc r13
    dec r12
    beq .xform_done : nop
    iwt r15, #.xform_loop : nop

.xform_done:
    sms (!V_PROJ_PTR), r11
    iwt r15, #GsuFinalize : nop

GsuBlock1End:
assert pc() <= $018400, "GSU Cache Block 1 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 2 ($01:8400 .. <= $01:85FF): Zero-LMS Register-Packed Gaussian Rasterizer
;   - Live regs: R2=py, R7=(clip<<15)|(span_en<<14)|(ox<<10)|(oy<<8)|span_h,
;                R9=(x0<<8)|stride, R10=gauss_row_ptr, R11=V_TH_OP
;   - r<=2 unclipped: ZERO LMS/SMS per row!
;   - r>=3 unclipped: 1-byte SPAN_PACKED dead-corner skip + 1-cycle solid-core PLOT!
;   - Pre-divided THRESH_BAYER_DUP[65][32] + zero-waste blt/getb/inc r14 dither!
;   - Walks ONLY occupied depth buckets [V_MAX_Z .. V_MIN_Z]!
; ============================================================================
org $018400

GsuRasterize:
    cache
    ; ROMBR=$41, V_END_BKT=V_MIN_Z*2, V_SOLID_W=0 already set by GsuFinalize/GsuMain!
    lms r0, (!V_MAX_Z) : add r0 : bra .bkt_ent : nop

.next_bkt:
    lms r0, (!V_BUCKET) : dec r0 : dec r0
    lms r3, (!V_END_BKT) : cmp r3 : bge .bkt_ent : nop
    rpix
    stop
    nop

.bkt_ent:
    sms (!V_BUCKET), r0
    iwt r3, #!BUCKET_HEAD
    to r3 : add r3
    ldw (r3)
    inc r0
    beq .next_bkt : dec r0

.node_loop:
    move r3, r0
    to r4 : ldw (r3) : inc r3 : inc r3
    to r5 : ldw (r3) : inc r3 : inc r3
    to r6 : ldw (r3) : inc r3 : inc r3
    ldw (r3)
    sms (!V_NEXT), r0

    from r5 : hib : color
    from r5 : to r8 : lob           ; R8 = r_px (1..15)
    from r8 : to r9 : add r8 : inc r9 ; R9_lo = stride = 2*r_px + 1

    ; R11 = !THRESH_LUT + (op << 5) (LIVE across entire splat!)
    from r6 : lob : swap : lsr : lsr : lsr
    iwt r3, #!THRESH_LUT : to r11 : add r3

    ; R7_hi = orig15 = (oy << 2) | ox directly! flags in R1 ($4000 if r>=5, $8000 if clipped)
    from r6 : hib : swap : move r7, r0
    ibt r1, #0
    from r8 : sub #5 : bmi .r_lt5 : nop
    iwt r1, #$4000
.r_lt5:

    ; X bounds ONCE per splat -> R9 = (x0<<8)|stride, R5 = dx_skip, V_SPAN_W if clipped
    ibt r3, #16
    from r4 : lob : sub r3 : move r10, r0
    ibt r5, #0 : sub r8 : bpl .x0_ok : nop
    with r5 : sub r0
    ibt r0, #0 : iwt r1, #$8000
.x0_ok:
    move r6, r0
    swap : to r9 : or r9
    from r10 : add r8
    iwt r12, #160 : cmp r12 : blt .x1_ok : nop
    dec r12 : move r0, r12 : iwt r1, #$8000
.x1_ok:
    sub r6 : inc r0 : sms (!V_SPAN_W), r0
    with r7 : or r1

    ; Y bounds ONCE per splat -> R2 = py, R7 |= span_h, R3 = dy_skip (R3 still 16!)
    from r4 : hib : sub r3 : move r10, r0
    ibt r3, #0 : sub r8 : bpl .y0_ok : nop
    with r3 : sub r0 : ibt r0, #0
.y0_ok:
    move r2, r0
    from r10 : add r8
    ibt r6, #127 : cmp r6 : blt .y1_ok : nop
    move r0, r6
.y1_ok:
    sub r2 : inc r0 : to r7 : or r7

    ; Single lookup R_META[r_px] = (gauss_off, row_id_off); R5 still = dx_skip!
    from r8 : add r8 : add r0
    iwt r6, #!R_META_OFF : to r14 : add r6
    getb : inc r14 : getbh : inc r14 : add r5 : move r10, r0
    getb : inc r14 : getbh : add r3 : sms (!V_ROW_ID), r0
    from r3 : umult r9 : with r10 : add r0 ; R10 = gauss_row_ptr (UMULT uses R9_lo = stride!)

.row_loop:
    ; R4 = R11 + ((((R7>>10) + py) & 3) << 3)  (ZERO LMS! orig15 = (oy<<2)|ox)
    from r7 : hib : lsr : lsr : add r2 : and #3
    mult #8 : to r4 : add r11

    ; Bit 14 of R7 == 1 iff (r>=3 && unclipped) -> SPAN_PACKED path!
    from r7 : add r7 : bpl .fast_row : nop

    ; r>=3 unclipped: read s_band at R4 + 7, then 1-byte SPAN_PACKED[s_band][row_id]!
    from r4 : to r14 : add #7 : getb
    swap : iwt r3, #!SPAN_PACKED : add r3
    lms r6, (!V_ROW_ID) : to r14 : add r6
    inc r6 : sms (!V_ROW_ID), r6    ; hides ROM fetch!
    getb
    moves r0, r0 : beq .fast_row : nop

    to r6 : and #15                 ; R6 = nz_pad
    from r9 : to r1 : hib           ; R1 = x0 (R0 still span_byte!)
    with r1 : add r6                ; R1 = x0 + nz_pad (R0 untouched!)
    lsr : lsr : lsr : lsr           ; R0 = k (0 or 2..15; sets Z!)
    bne .do_3zone : nop

    ; Dead-corner skip only (k == 0, nz_pad = R6 > 0)
    from r9 : lob : sub r6 : to r8 : sub r6
    bra .load_th : nop

.do_3zone:
    ; 3-Zone Solid Core (k = R0 >= 2, nz_pad = R6, R1 = x0 + nz_pad)
    sms (!V_TH_ROW), r4
    move r3, r0
    add r0 : dec r0 : move r12, r0 : sms (!V_SOLID_W), r12
    from r9 : lob : lsr : inc r0 : sub r6 : to r8 : sub r3 ; wL
    sms (!V_WL), r8
    bne .load_th : nop
    iwt r15, #.zone2_solid : nop

.fast_row:
    ; ZERO-LMS fast path for r<=2 unclipped (1 LMS only if clipped bit 15 == 1)!
    from r9 : to r1 : hib           ; R1 = x0
    from r9 : to r8 : lob           ; R8 = stride
    moves r7, r7 : bpl .f_unclip : nop
    lms r8, (!V_SPAN_W)
.f_unclip:
    ibt r6, #0

.load_th:
    ; Compute R14 = R4 + ((R1 + ox) & 3) with ZERO LMS! (ox = (R7 >> 8) & 3)
    from r7 : hib : add r1 : and #3
    to r14 : add r4
    to r3 : getb : inc r14
    to r4 : getb : inc r14
    to r5 : getb : inc r14
    getb
    from r10 : to r14 : add r6      ; R14 = gauss_row_ptr + g_off (starts g[0] fetch!)
    move r6, r0                     ; R6 = T3 (hides g[0] fetch!)
    getb : inc r14                  ; R0 = g[0], starts g[1] fetch!
    from r8 : to r12 : lsr          ; R12 = w >> 1 (hides g[1] fetch, R0 untouched!)
    with r12 : lsr : beq .ds_rem : nop
    move r13, r15
.ds_quad:
    from r3 : cmp r0 : blt .q0 : getb : inc r14 : bra .e0 : inc r1
.q0: inc r14 : plot
.e0:
    from r4 : cmp r0 : blt .q1 : getb : inc r14 : bra .e1 : inc r1
.q1: inc r14 : plot
.e1:
    from r5 : cmp r0 : blt .q2 : getb : inc r14 : bra .e2 : inc r1
.q2: inc r14 : plot
.e2:
    from r6 : cmp r0 : blt .q3 : getb : inc r14 : bra .e3 : inc r1
.q3: inc r14 : plot
.e3:
    loop : nop

.ds_rem:
    from r8 : to r12 : and #3
    beq .ds_done : nop
    from r3 : cmp r0 : bge .f0 : inc r1 : dec r1 : plot
.f0: dec r12 : beq .ds_done : nop
    getb : inc r14
    from r4 : cmp r0 : bge .f1 : inc r1 : dec r1 : plot
.f1: dec r12 : beq .ds_done : nop
    getb : inc r14
    from r5 : cmp r0 : bge .ds_done : inc r1 : dec r1 : plot

.ds_done:
    from r7 : add r7 : bpl .row_next : nop
    lms r12, (!V_SOLID_W) : moves r12, r12 : beq .row_next : nop

.zone2_solid:
    ibt r0, #0 : sms (!V_SOLID_W), r0
    move r13, r15
.solid_lp:
    loop
    plot
    lms r8, (!V_WL) : moves r8, r8 : beq .row_next : nop
    from r9 : hib : from r1 : to r6 : sub r0
    lms r4, (!V_TH_ROW)
    iwt r15, #.load_th : nop

.row_next:
    from r9 : lob : with r10 : add r0
    inc r2
    dec r7 : from r7 : lob : beq .splat_done : nop
    iwt r15, #.row_loop : nop

.splat_done:
    lms r0, (!V_NEXT) : inc r0 : bne .next_node : dec r0
    iwt r15, #.next_bkt : nop
.next_node:
    iwt r15, #.node_loop : nop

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
; Natural-Color 3D Particle Scene Morph (A <-> B) + Mid-Flight Swirl & Tighten
; ============================================================================
org $019000

GsuVfxMorph:
    cache
    ibt r0, #!LUT_BANK
    romb

    ; sin_v = SIN_LUT[phase]; arc_k = sin_v >> 1; shrink_k = fmult_rol(sin_v, sin_v)
    lms r1, (!V_VFX_PHASE)
    from r1 : lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    move r3, r0
    move r6, r0
    asr
    sms (!V_FX_P2), r0      ; arc_k = sin_v >> 1
    from r3 : fmult : rol
    sms (!V_FX_P4), r0      ; shrink_k = fmult_rol(sin_v, sin_v) in [0, 32766]

    ; t_q15 = (32767 - COS_LUT[phase]) >> 1 (logical shift!)
    ibt r3, #64
    from r1 : add r3 : lob : add r0
    move r14, r0
    getb : inc r14 : getbh
    move r3, r0
    iwt r0, #32767 : sub r3 : lsr
    sms (!V_FX_P0), r0      ; t_q15

    ; blend_u = clamp(fmult_rol(t_q15 - 4096, 342), 0, 256)
    iwt r1, #4096
    sub r1
    bpl .m_bu_pos : nop
    ibt r0, #0
    bra .m_bu_set : nop
.m_bu_pos:
    iwt r1, #24576
    cmp r1 : blt .m_bu_mid : nop
    iwt r0, #256
    bra .m_bu_set : nop
.m_bu_mid:
    iwt r6, #342
    fmult : rol
.m_bu_set:
    sms (!V_FX_P3), r0      ; blend_u in [0..256]

    ; Init staggered threshold = 0 & MORPH_REMAP_A/B bases for cur scene
    ibt r0, #0
    sms (!V_FX_P1), r0      ; thresh = (i * 73) & 255
    lms r0, (!V_SCENE_IDX)
    lob : swap              ; scene_idx << 8
    iwt r1, #!MORPH_REMAP_A
    add r1 : sms (!V_MORPH_RA), r0
    iwt r1, #$0400
    add r1 : sms (!V_MORPH_RB), r0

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

    ; Organic vortex particle tightening: rad_new = rad_lerp - fmult(rad_lerp, shrink_k)
    lms r6, (!V_FX_P4)
    from r10 : fmult : from r10 : sub r0 : move r10, r0

    ; Per-splat staggered dual-palette crossfade: thresh = (i * 73) & 255
    ; Both Scene A (4..129) and Scene B (130..255) colors coexist in PAL_MORPH!
    lms r0, (!V_FX_P1)
    move r5, r0             ; R5 = cur thresh (0..255)
    ibt r3, #73 : add r3 : lob
    sms (!V_FX_P1), r0      ; next thresh = (thresh + 73) & 255

    lms r3, (!V_FX_P3)      ; R3 = blend_u (0..256)
    from r5 : cmp r3 : blt .m_pick_b : nop
    lms r1, (!V_MORPH_RA)
    bra .m_remap : nop
.m_pick_b:
    move r11, r4            ; Scene B col_op
    lms r1, (!V_MORPH_RB)
.m_remap:
    ibt r0, #!LUT_BANK
    romb
    from r11 : to r3 : lob  ; raw color_idx
    from r1 : to r14 : add r3
    getb                    ; remapped color_idx in PAL_MORPH!
    move r3, r0
    iwt r1, #$FF00
    from r11 : and r1
    or r3
    move r11, r0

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
; CACHE BLOCK 9 ($01:9200 .. <= $01:93FF): Transform/Project/Sort/Bounds from !VFX_BUF
; ============================================================================
org $019200

GsuXformSram:
    cache
    iwt r0, #!VFX_BUF
    sms (!V_VFX_PTR), r0

    lms r12, (!V_VFX_NACT)
    moves r12, r12
    bne .xs_go : nop
    iwt r15, #GsuFinalize : nop

.xs_go:
    iwt r11, #!PROJ_BASE    ; R11 = proj_ptr (LIVE across entire loop!)

.xs_loop:
    lms r3, (!V_VFX_PTR)
    to r7  : ldw (r3) : inc r3 : inc r3  ; x
    to r8  : ldw (r3) : inc r3 : inc r3  ; y
    to r9  : ldw (r3) : inc r3 : inc r3  ; z
    to r10 : ldw (r3) : inc r3 : inc r3  ; rad
    ldw (r3) : inc r3 : inc r3 : sms (!V_COL_OP), r0
    ldw (r3) : inc r3 : inc r3 : sms (!V_SPLAT_IDX), r0
    sms (!V_VFX_PTR), r3

    ; vz_rel = fmult(x,R20) + fmult(y,R21) + fmult(z,R22) + (cam_dist-8192)
    lms r6, (!V_R20) : from r7 : to r3 : fmult
    lms r6, (!V_R21) : from r8 : fmult : with r3 : add r0
    lms r6, (!V_R22) : from r9 : fmult : with r3 : add r0
    lms r0, (!V_CAM_REL) : add r3
    bpl .xs_z_ok : nop
    iwt r15, #.xs_next : nop
.xs_z_ok:
    add r0 : hib
    sms (!V_ZIDX), r0

    ; inv_z = INV_Z_SRAM[z_idx] (from Cart SRAM!)
    add r0
    iwt r4, #!INV_Z_SRAM
    to r4 : add r4
    to r4 : ldw (r4)

    ; r_px = clamp(fmult(radius_q13, inv_z), 1, 15) -> R5
    move r6, r4
    from r10 : fmult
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
    move r2, r0             ; R2 = sx

    ; vy = fmult(x,R10) + fmult(y,R11) + fmult(z,R12); sy = 64 - fmult(vy, inv_z)
    lms r6, (!V_R10) : from r7 : to r3 : fmult
    lms r6, (!V_R11) : from r8 : fmult : with r3 : add r0
    lms r6, (!V_R12) : from r9 : fmult : with r3 : add r0
    move r6, r4 : from r3 : fmult
    ibt r3, #64 : from r3 : sub r0
    to r3 : add r5 : bpl .xs_ylo : nop
    iwt r15, #.xs_next : nop
.xs_ylo:
    to r3 : sub r5 : iwt r1, #128 : from r3 : cmp r1 : blt .xs_yhi : nop
    iwt r15, #.xs_next : nop
.xs_yhi:
    move r10, r0            ; R10 = sy

    ; Packed dirty bounds (1 LMS per axis!)
    ibt r3, #32
    lms r4, (!V_X_MM)
    from r2 : add r3 : move r6, r0
    sub r5 : from r4 : to r1 : lob : cmp r1 : bge .xs_nx0 : nop
    move r1, r0 : from r4 : hib : swap : to r4 : or r1 : sms (!V_X_MM), r4
.xs_nx0:
    from r6 : add r5 : from r4 : to r1 : hib : cmp r1 : blt .xs_nx1 : nop
    swap : move r1, r0 : from r4 : lob : to r4 : or r1 : sms (!V_X_MM), r4
.xs_nx1:
    lms r4, (!V_Y_MM)
    from r10 : add r3 : move r6, r0
    sub r5 : from r4 : to r1 : lob : cmp r1 : bge .xs_ny0 : nop
    move r1, r0 : from r4 : hib : swap : to r4 : or r1 : sms (!V_Y_MM), r4
.xs_ny0:
    from r6 : add r5 : from r4 : to r1 : hib : cmp r1 : blt .xs_ny1 : nop
    swap : move r1, r0 : from r4 : lob : to r4 : or r1 : sms (!V_Y_MM), r4
.xs_ny1:
    lms r6, (!V_ZIDX)
    lms r4, (!V_Z_MM)
    from r4 : to r1 : lob : from r6 : cmp r1 : bge .xs_nz0 : nop
    from r4 : hib : swap : to r4 : or r6 : sms (!V_Z_MM), r4
.xs_nz0:
    from r4 : to r1 : hib : from r6 : cmp r1 : blt .xs_nz1 : nop
    from r6 : swap : move r1, r0 : from r4 : lob : to r4 : or r1 : sms (!V_Z_MM), r4
.xs_nz1:

    ; Emit 8B projected splat record at R11 & push LIFO onto BUCKET_HEAD[z_idx]
    move r3, r11

    ibt r1, #16
    from r10 : add r1 : swap
    with r2 : add r1
    or r2
    stw (r3) : inc r3 : inc r3

    lms r0, (!V_COL_OP) : move r4, r0
    swap : iwt r1, #$FF00 : and r1 : or r5
    stw (r3) : inc r3 : inc r3

    lms r0, (!V_SPLAT_IDX) : and #15 : swap
    to r1 : from r4 : hib : or r1
    stw (r3) : inc r3 : inc r3

    from r6 : add r6
    iwt r1, #!BUCKET_HEAD : to r4 : add r1
    ldw (r4)
    stw (r3) : inc r3 : inc r3
    from r11 : stw (r4)
    move r11, r3

.xs_next:
    dec r12
    beq .xs_done : nop
    iwt r15, #.xs_loop : nop

.xs_done:
    sms (!V_PROJ_PTR), r11
    iwt r15, #GsuFinalize : nop

GsuBlock9End:
assert pc() <= $019400, "GSU Cache Block 9 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 10 ($01:9400 .. <= $01:95FF): Dirty-Tile Bounds Finalizer
; + Dedicated Fast Point-Cloud Rasterizer (V_RMODE == 1)
; ============================================================================
org $019400

GsuFinalize:
    cache
    ; Compute V_VISCNT = (V_PROJ_PTR - !PROJ_BASE) >> 3 ONCE!
    lms r0, (!V_PROJ_PTR)
    iwt r1, #!PROJ_BASE : sub r1
    lsr : lsr : lsr
    sms (!V_VISCNT), r0
    moves r0, r0
    bne .fin_vis : nop
    ; 0 visible splats: mark dirty bounds empty and exit cleanly!
    ibt r0, #20 : sms (!V_MIN_TX), r0
    ibt r0, #16 : sms (!V_MIN_TY), r0
    iwt r0, #255 : sms (!V_MIN_Z), r0
    ibt r0, #0 : sms (!V_MAX_Z), r0
    ibt r0, #$FF
    sms (!V_MAX_TX), r0
    sms (!V_MAX_TY), r0
    rpix : stop : nop

.fin_vis:
    ; Unpack packed V_X_MM / V_Y_MM (biased +32) -> clamped tile coords!
    ibt r3, #32
    lms r4, (!V_X_MM)
    from r4 : lob : sub r3
    bpl .ftx0_lo : nop
    ibt r0, #0
.ftx0_lo:
    lsr : lsr : lsr : sms (!V_MIN_TX), r0

    from r4 : hib : sub r3
    iwt r1, #159 : cmp r1 : blt .ftx1_hi : nop
    move r0, r1
.ftx1_hi:
    lsr : lsr : lsr : sms (!V_MAX_TX), r0

    lms r4, (!V_Y_MM)
    from r4 : lob : sub r3
    bpl .fty0_lo : nop
    ibt r0, #0
.fty0_lo:
    lsr : lsr : lsr : sms (!V_MIN_TY), r0

    from r4 : hib : sub r3
    ibt r1, #127 : cmp r1 : blt .fty1_hi : nop
    move r0, r1
.fty1_hi:
    lsr : lsr : lsr : sms (!V_MAX_TY), r0

    ; Unpack V_Z_MM -> V_MIN_Z, V_MAX_Z, V_END_BKT = V_MIN_Z*2, ROMBR = $41
    lms r4, (!V_Z_MM)
    from r4 : lob : sms (!V_MIN_Z), r0 : add r0 : sms (!V_END_BKT), r0
    from r4 : hib : sms (!V_MAX_Z), r0
    ibt r0, #!LUT_BANK : romb

    ; Dispatch: V_RMODE == 0 -> GsuRasterize (Block 2), else Point Cloud (here!)
    lms r0, (!V_RMODE)
    moves r0, r0
    bne GsuRasterPts : nop
    iwt r15, #GsuRasterize : nop

GsuRasterPts:
    lms r0, (!V_MAX_Z) : add r0 : sms (!V_BUCKET), r0

.pbkt_loop:
    lms r0, (!V_BUCKET)
    iwt r3, #!BUCKET_HEAD
    to r3 : add r3
    ldw (r3)
    inc r0
    bne .phas_node : nop
    iwt r15, #.pnext_bkt : nop
.phas_node:
    dec r0

.pnode_loop:
    move r3, r0
    to r4 : ldw (r3) : inc r3 : inc r3
    to r5 : ldw (r3) : inc r3 : inc r3
    inc r3 : inc r3
    ldw (r3)
    sms (!V_NEXT), r0

    from r5 : hib : color
    from r4 : lob : ibt r3, #16 : sub r3
    bmi .ppt_done : nop
    move r1, r0
    iwt r3, #159 : from r1 : cmp r3 : bge .ppt_done : nop
    from r4 : hib : ibt r3, #16 : sub r3
    bmi .ppt_done : nop
    move r2, r0
    iwt r3, #127 : from r2 : cmp r3 : bge .ppt_done : nop
    plot : plot
    dec r1 : dec r1 : inc r2
    plot : plot
.ppt_done:
    lms r0, (!V_NEXT) : inc r0 : beq .pnext_bkt : nop
    dec r0 : iwt r15, #.pnode_loop : nop

.pnext_bkt:
    lms r0, (!V_BUCKET) : dec r0 : dec r0 : sms (!V_BUCKET), r0
    lms r3, (!V_END_BKT) : cmp r3 : blt .pall_done : nop
    iwt r15, #.pbkt_loop : nop

.pall_done:
    rpix
    stop
    nop

GsuBlock10End:
assert pc() <= $019600, "GSU Cache Block 10 exceeded 512 bytes!"
