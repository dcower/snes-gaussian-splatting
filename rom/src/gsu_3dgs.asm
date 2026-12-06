; ============================================================================
; SNES SuperFX (GSU-2 @ 21.47 MHz) Real-Time 3D Gaussian Splatting Engine
; ============================================================================
; Implements SPEC.md bit-for-bit on genuine 1993 SuperFX GSU-2 hardware:
;   - Cache Block 0 ($01:8000, <=512B): Clear 20KB Mode 3 FB, clear 256 sort
;     buckets, copy Bayer4 LUT, compute 3x3 camera matrix R(yaw,pitch) via FMULT+ROL
;   - Cache Block 1 ($01:8200, <=512B): Read 12B splats from ROMBR=$42, 3x3
;     FMULT transform, perspective projection via INV_Z_LUT, frustum cull,
;     O(N) LIFO radix bucket insertion into 256 depth bins
;   - Cache Block 2 ($01:8400, <=512B): Back-to-front bucket traversal (255..0),
;     screen-clipped bounding box, GAUSS_LUT + 4x4 Bayer ordered dithering
;     (4-pixel unrolled inner loop, zero SRAM reads) + hardware PLOT + RPIX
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

!BUCKET_HEAD = $0200    ; 256 x u16 ($0200..$03FF)
!FB_BASE     = $0400    ; SCBR=$01: 160x128 8bpp = 20,480B ($0400..$53FF)
!PROJ_BASE   = $5400    ; up to 2048 x 8B ($5400..$93FF)

; ---- ROM Bank $41 LUT offsets ----
!LUT_BANK    = $41
!SIN_LUT     = $0000    ; 256 x i16
!INV_Z_LUT   = $0200    ; 256 x i16
!GAUSS_OFF   = $0400    ; 16 x u16
!BAYER_ROM   = $0420    ; 32B duplicated Bayer4x4

; ============================================================================
; CACHE BLOCK 0 ($01:8000 .. <= $01:81FF): Init, Clear FB/Buckets, Camera R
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
    ;    R7 = sy, R8 = cy, R9 = sp, R10 = cp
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
    move r6, r7             ; R6 = sy
    from r9 : fmult : rol
    sms (!V_R10), r0

    ; R20 = (-cp * sy) >> 15  (R6 still sy)
    ibt r0, #$00 : sub r10  ; R0 = -cp
    fmult : rol
    sms (!V_R20), r0

    ; R12 = (-sp * cy) >> 15
    move r6, r8             ; R6 = cy
    ibt r0, #$00 : sub r9   ; R0 = -sp
    fmult : rol
    sms (!V_R12), r0

    ; R22 = (cp * cy) >> 15  (R6 still cy)
    from r10 : fmult : rol
    sms (!V_R22), r0

    ; 5. Init transform state: V_CAM_REL = cam_dist - 8192, V_VISCNT = 0, etc.
    lms r0, (!V_CAMDIST)
    iwt r3, #8192
    sub r3
    sms (!V_CAM_REL), r0

    ibt r0, #$00
    sms (!V_VISCNT), r0
    sms (!V_SPLAT_IDX), r0
    iwt r0, #!PROJ_BASE
    sms (!V_PROJ_PTR), r0
    lms r0, (!V_SPLOFF)
    sms (!V_SPLCUR), r0

    ; Jump to Cache Block 1 (Transform + Project + Bucket Sort)
    iwt r15, #GsuTransform
    nop

GsuBlock0End:
assert pc() <= $018200, "GSU Cache Block 0 exceeded 512 bytes!"

; ============================================================================
; CACHE BLOCK 1 ($01:8200 .. <= $01:83FF): Transform, Project, Cull & Sort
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
    ; Set ROMBR = V_SPLBANK and load 12B splat from V_SPLCUR
    lms r0, (!V_SPLBANK)
    romb
    lms r14, (!V_SPLCUR)

    ; Read x->R7, y->R8, z->R9, radius_q13->V_SPLAT_RAD, col/op->V_COL_OP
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
    inc r14 : inc r14       ; skip 2 pad/flags bytes
    sms (!V_SPLCUR), r14

    ; Compute vz_rel = fmult(x,R20) + fmult(y,R21) + fmult(z,R22) + (cam_dist-8192)
    lms r6, (!V_R20)
    from r7 : to r3 : fmult
    lms r6, (!V_R21)
    from r8 : fmult
    with r3 : add r0
    lms r6, (!V_R22)
    from r9 : fmult
    with r3 : add r0
    lms r0, (!V_CAM_REL)
    add r3                  ; R0 = vz - 8192 (sets S flag!)
    bpl .z_near_ok
    nop
    iwt r15, #.xform_cull
    nop
.z_near_ok:

    ; z_idx = (vz - 8192) >> 7 = (R0 << 1) >> 8
    add r0
    hib                     ; R0 = z_idx (0..255)
    sms (!V_ZIDX), r0

    ; Lookup inv_z = INV_Z_LUT[z_idx] in ROMBR = $41
    ; CRITICAL GSU-2 pipeline rule: set ROMBR *BEFORE* writing R14!
    move r3, r0             ; R3 = z_idx
    ibt r0, #!LUT_BANK
    romb
    from r3 : add r3        ; R0 = z_idx * 2
    iwt r4, #!INV_Z_LUT
    to r14 : add r4
    to r4 : getb : inc r14
    with r4 : getbh         ; R4 = inv_z

    ; Compute r_px = clamp(fmult(radius_q13, inv_z), 1, 15) -> R5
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
    move r5, r0             ; R5 = r_px (1..15)

    ; Compute vx = fmult(x, R00) + fmult(z, R02)  (R01 == 0!)
    lms r6, (!V_R00)
    from r7 : to r3 : fmult
    lms r6, (!V_R02)
    from r9 : fmult
    with r3 : add r0        ; R3 = vx

    ; sx = 80 + fmult(vx, inv_z) -> R0
    move r6, r4             ; R6 = inv_z
    from r3 : fmult
    ibt r3, #80
    add r3                  ; R0 = sx

    ; Cull X (R0 remains sx throughout!)
    to r3 : add r5          ; R3 = sx + r_px, sets S flag
    bpl .x_lo_ok
    nop
    iwt r15, #.xform_cull
    nop
.x_lo_ok:
    to r3 : sub r5          ; R3 = sx - r_px
    iwt r1, #160
    from r3 : cmp r1
    blt .x_hi_ok
    nop
    iwt r15, #.xform_cull
    nop
.x_hi_ok:
    ibt r3, #16
    add r3                  ; R0 = sx + 16 (1..190)
    sms (!V_SX_BIAS), r0

    ; Compute vy = fmult(x,R10) + fmult(y,R11) + fmult(z,R12)
    lms r6, (!V_R10)
    from r7 : to r3 : fmult
    lms r6, (!V_R11)
    from r8 : fmult
    with r3 : add r0
    lms r6, (!V_R12)
    from r9 : fmult
    with r3 : add r0        ; R3 = vy

    ; sy = 64 - fmult(vy, inv_z) -> R0
    move r6, r4             ; R6 = inv_z
    from r3 : fmult
    ibt r3, #64
    from r3 : sub r0        ; R0 = sy

    ; Cull Y (R0 remains sy throughout!)
    to r3 : add r5          ; R3 = sy + r_px, sets S flag
    bmi .xform_cull
    nop
    to r3 : sub r5          ; R3 = sy - r_px
    iwt r1, #128
    from r3 : cmp r1
    bge .xform_cull
    nop
    ibt r3, #16
    add r3                  ; R0 = sy + 16 (1..158)

    ; ---- Emit 8-byte projected splat record & push LIFO onto BUCKET_HEAD[z_idx] ----
    lms r3, (!V_PROJ_PTR)
    move r11, r3            ; R11 = node_ptr

    ; Word 0: (sy_bias << 8) | sx_bias
    swap                    ; R0 = sy_bias << 8
    lms r1, (!V_SX_BIAS)
    or r1
    stw (r3) : inc r3 : inc r3

    ; Word 1: (color_idx << 8) | r_px
    lms r0, (!V_COL_OP)     ; low=color_idx, high=opacity_q6
    move r4, r0
    swap
    iwt r1, #$FF00
    and r1                  ; R0 = color_idx << 8
    or r5                   ; | r_px
    stw (r3) : inc r3 : inc r3

    ; Word 2: ((splat_idx & 15) << 8) | opacity_q6
    lms r0, (!V_SPLAT_IDX)
    and #15
    swap
    to r1 : from r4 : hib   ; R1 = opacity_q6
    or r1
    stw (r3) : inc r3 : inc r3

    ; Word 3: next_ptr = BUCKET_HEAD[z_idx]; BUCKET_HEAD[z_idx] = node_ptr
    lms r0, (!V_ZIDX)
    add r0
    iwt r1, #!BUCKET_HEAD
    to r4 : add r1          ; R4 = &BUCKET_HEAD[z_idx]
    ldw (r4)                ; R0 = old head
    stw (r3) : inc r3 : inc r3
    from r11 : stw (r4)     ; BUCKET_HEAD[z_idx] = node_ptr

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
; ============================================================================
org $018400

GsuRasterize:
    cache
    ibt r0, #!LUT_BANK
    romb                    ; ROMBR = $41 for entire raster pass!

    iwt r0, #510            ; bucket_off = 255 * 2 down to 0
    sms (!V_BUCKET), r0

.bkt_loop:
    lms r0, (!V_BUCKET)
    iwt r3, #!BUCKET_HEAD
    to r3 : add r3
    ldw (r3)                ; R0 = node ptr ($FFFF = empty)
    inc r0                  ; $FFFF + 1 == 0!
    bne .has_node
    nop
    iwt r15, #.next_bkt
    nop
.has_node:
    dec r0                  ; restore node ptr

.node_loop:
    move r3, r0             ; R3 = node ptr
    to r4 : ldw (r3) : inc r3 : inc r3   ; R4 = w0 (sx_bias, sy_bias)
    to r5 : ldw (r3) : inc r3 : inc r3   ; R5 = w1 (r_px, color_idx)
    to r6 : ldw (r3) : inc r3 : inc r3   ; R6 = w2 (opacity_q6, ox_oy)
    ldw (r3)
    sms (!V_NEXT), r0

    ; Set hardware PLOT color = color_idx (high byte of R5)
    from r5 : hib
    color

    ; Check V_RMODE: 0 = Full Gaussian Blend, 1 = Splat-Center 2x2 Point Cloud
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
    ; Extract r_px -> R8, opacity_q6 -> R7, ox -> V_OX, oy -> V_OY
    from r5 : to r8 : lob   ; R8 = r_px (1..15)
    from r6 : to r7 : lob   ; R7 = opacity_q6 (4..64)
    from r6 : hib           ; R0 = (oy << 2) | ox
    to r3 : and #3
    sms (!V_OX), r3
    lsr : lsr : and #3
    sms (!V_OY), r0

    ; g_stride = 2*r_px + 1 -> R9
    from r8 : to r9 : add r8
    inc r9

    ; ---- Clip X: sx = (w0 & $FF) - 16 ----
    from r4 : lob
    ibt r3, #16
    sub r3                  ; R0 = sx
    move r10, r0            ; R10 = sx
    sub r8                  ; R0 = x0 = sx - r_px
    ibt r11, #0             ; R11 = dx_start
    bpl .x0_ok
    nop
    ibt r11, #0
    with r11 : sub r0       ; dx_start = -x0
    ibt r0, #0
.x0_ok:
    sms (!V_X0), r0
    move r3, r0             ; R3 = x0
    lms r0, (!V_OX)
    add r3 : and #3
    sms (!V_BX_OFF), r0

    from r10 : add r8       ; R0 = x1 = sx + r_px
    iwt r1, #160
    cmp r1
    blt .x1_ok
    nop
    iwt r0, #159
.x1_ok:
    sub r3 : inc r0         ; R0 = span_w = x1 - x0 + 1
    move r3, r0
    from r9 : sub r3
    sms (!V_GSTEP), r0
    from r3 : and #3
    sms (!V_REM), r0
    from r3 : lsr : lsr
    sms (!V_QUAD_CNT), r0

    ; ---- Clip Y: sy = (w0 >> 8) - 16 ----
    from r4 : hib
    ibt r3, #16
    sub r3                  ; R0 = sy
    move r10, r0
    sub r8                  ; R0 = y0 = sy - r_px
    ibt r3, #0              ; R3 = dy_start
    bpl .y0_ok
    nop
    ibt r3, #0
    with r3 : sub r0        ; dy_start = -y0
    ibt r0, #0
.y0_ok:
    move r2, r0             ; R2 = cur_y = y0 (hardware PLOT Y reg!)
    from r10 : add r8       ; R0 = y1 = sy + r_px
    iwt r1, #128
    cmp r1
    blt .y1_ok
    nop
    ibt r0, #127
.y1_ok:
    sub r2 : inc r0         ; R0 = span_h = y1 - y0 + 1
    sms (!V_SPAN_H), r0

    ; ---- Starting GAUSS_LUT ptr: R14 = GAUSS_OFF[r_px] + dy_start*g_stride + dx_start ----
    from r8 : add r8
    iwt r1, #!GAUSS_OFF
    to r14 : add r1
    getb : inc r14
    getbh                   ; R0 = base offset of GAUSS_LUT[r_px]
    add r11                 ; + dx_start
    move r10, r0
    from r3 : umult r9      ; R0 = dy_start * g_stride
    to r14 : add r10        ; R14 = exact starting byte in GAUSS_LUT!

    ; ---- Scanline Loop (R2 = py, R7 = opacity_q6, R14 = GAUSS_LUT ptr) ----
.row_loop:
    ; Load rotated Bayer4 row (b0,b1,b2,b3) -> (R3,R4,R5,R6) from V_BAYER_DUP
    lms r0, (!V_OY)
    add r2 : and #3
    add r0 : add r0 : add r0 ; * 8
    lms r3, (!V_BX_OFF)
    add r3
    ibt r3, #!V_BAYER_DUP
    to r8 : add r3
    to r3 : ldb (r8) : inc r8
    to r4 : ldb (r8) : inc r8
    to r5 : ldb (r8) : inc r8
    to r6 : ldb (r8)

    lms r1, (!V_X0)         ; R1 = x0 (hardware PLOT X reg!)

    ; 4-pixel unrolled inner loop (ZERO SRAM reads, ~11 cycles/pixel!)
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
    ; Flush SuperFX pixel cache to SRAM before STOP!
    rpix
    stop
    nop

GsuBlock2End:
assert pc() <= $018600, "GSU Cache Block 2 exceeded 512 bytes!"
