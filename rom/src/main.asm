; ============================================================================
; SUPER FX2: PROJECT GAUSS (1993 CES Tech Demo) — Real-Time 3DGS on SNES
; ============================================================================
; Main CPU: Ricoh 5A22 (65C816 @ 3.58 MHz)
; Coprocessor: SuperFX GSU-2 @ 21.47 MHz (src/gsu_3dgs.asm)
; Display: Mode 3 (BG1 = 8bpp 160x128 3DGS framebuffer double-buffered in VRAM,
;                  BG2 = 4bpp 1993 Argonaut/Nintendo CES Tech-Demo HUD)
; Controls:
;   D-Pad  : Orbit camera (auto-disables turntable spin)
;   L / R  : Zoom in / out
;   X      : Toggle Splat-Center Point Cloud (PTS) vs Full Gaussian Blend (GAUS)
;   Select : Switch specimen (01 <-> 02)
;   Start  : Toggle auto-turntable spin
;   B      : Reset camera to front (yaw=0, pitch=0)
; ============================================================================

lorom

; ---- WRAM Direct Page Variables ($00:0000..$00:00FF -> $7E:0000..$7E:00FF) ----
!TMP0        = $00
!TMP1        = $02
!TMP2        = $04
!TMP3        = $06
!VR_BUF_IDX  = $08      ; 0 = drawing to Buffer A ($0000), 1 = Buffer B ($3000)
!IRQ_FLAG    = $0A      ; set by V-IRQ handler
!NMI_FLAG    = $0C      ; set by NMI handler
!JOY_CUR     = $0E      ; current 16-bit joypad state

; Telemetry block ($0010..$001F — read by snes_runner for exact verification)
!TEL_VBLANKS = $10      ; total 60Hz VBlanks elapsed
!TEL_FRAMES  = $12      ; total 3DGS frames rendered by GSU-2
!TEL_LASTVBL = $14      ; VBlanks taken by last frame
!TEL_YAW     = $16      ; current yaw (0..255)
!TEL_PITCH   = $18      ; current pitch (-48..+48)
!TEL_SCENE   = $1A      ; current specimen index
!TEL_VISIBLE = $1C      ; visible splats last frame
!TEL_FPS     = $1E      ; integer FPS estimate for HUD

!JOY_PREV    = $20      ; previous joypad state (edge detection)
!JOY_NEW     = $22      ; newly pressed buttons
!NUM_SCENES  = $24      ; from SPLATS.BIN header
!CUR_NSPLATS = $26      ; active specimen splat count
!CUR_SPLOFF  = $28      ; active specimen splats byte offset in CUR_SPLBANK
!CUR_PALOFF  = $2A      ; active specimen palette byte offset in CUR_PALBANK
!DEF_CAMDIST = $2C      ; default cam_dist from SPLATS.BIN header
!CUR_CAMDIST = $2E      ; current cam_dist (L/R zoom)
!AUTO_ORBIT  = $30      ; 1 = auto-turntable spin (default ON!), 0 = manual
!PREV_VBL    = $32      ; vblank count at start of frame
!RENDER_MODE = $34      ; 0 = Full Gaussian Blend (GAUS), 1 = Point Cloud (PTS)
!CUR_SPLBANK = $36      ; active specimen splats ROM bank ($42..$43)
!CUR_PALBANK = $38      ; active specimen palette ROM bank ($42..$43)
!HUD_ROW_BUF = $0300    ; 64-byte (32-tile) staging buffer in WRAM for HUD DMA

; ---- SNES SuperFX LoROM Header ($00:FFB0..$00:FFFF) ----
org $00FFB0
    db "01"                  ; Maker code
    db "3DGS"                ; Game code
    db 0,0,0,0,0,0           ; Reserved
    db $00                   ; Expansion Flash size (none)
    db $06                   ; Expansion RAM size: 64 KB ($70:0000-$70:FFFF)
    db $00, $00              ; Special version, chipset subtype

org $00FFC0
    db "SUPERFX 2026 RELICS  " ; 21-byte SNES ROM header title
    db $20                   ; Slow LoROM
    db $15                   ; SuperFX + RAM + Battery
    db $08                   ; ROM size: 256 KB
    db $00                   ; Standard RAM size (0; SuperFX uses $FFBD)
    db $01                   ; USA / NTSC 60 Hz
    db $33                   ; Extended header valid
    db $00                   ; Version 1.0
    dw $0000, $FFFF          ; Checksum complement & checksum (patched by build.py)

org $00FFE4
    dw EmptyIrq, EmptyIrq, EmptyIrq, NmiHandler, EmptyIrq, IrqHandler
org $00FFF4
    dw EmptyIrq, EmptyIrq, EmptyIrq, EmptyIrq, Reset, EmptyIrq

; ============================================================================
; Bank $00: 65C816 Main Program ($00:8000..$00:FFFF)
; ============================================================================
org $008000
arch 65816

EmptyIrq:
    rti

NmiHandler:
    php
    rep #$30
    pha
    sep #$20
    lda $4210                ; Acknowledge NMI
    rep #$20
    inc !TEL_VBLANKS
    lda #$0001
    sta !NMI_FLAG
    pla
    plp
    rti

IrqHandler:
    php
    rep #$30
    pha
    sep #$20
    lda $4211                ; Acknowledge V-IRQ
    rep #$20
    lda #$0001
    sta !IRQ_FLAG
    pla
    plp
    rti

Reset:
    sei
    clc
    xce                      ; Native 65816 mode
    rep #$38                 ; 16-bit A/X/Y, decimal off
    ldx #$1FFF
    txs
    lda #$0000
    tcd                      ; Direct Page = $0000
    sep #$20
    lda #$00
    pha
    plb                      ; Data Bank = $00

    ; Forced blank & disable interrupts/DMA
    lda #$80
    sta $2100
    stz $4200
    stz $420B
    stz $420C
    stz $212E : stz $212F
    stz $2130 : stz $2131

    ; Clear DP ($0000..$00FF)
    ldx #$0000
.clr_dp:
    stz $00,x
    inx
    cpx #$0100
    bne .clr_dp

    ; Install SuperFX RON=1 WRAM NMI vector trampoline at $00:0108
    lda #$4C                 ; JMP WramNmiDest
    sta $0108
    rep #$20
    lda #WramNmiDest
    sta $0109
    sep #$20

    ; Copy relocatable WRAM GSU runner & NMI handler to $0200
    ldx #$0000
.copy_wram:
    lda WramCodeSrc,x
    sta $0200,x
    inx
    cpx.w #(WramCodeEnd-WramCodeSrc)
    bne .copy_wram

    ; Ensure GSU is stopped and SNES owns ROM+RAM (SCMR=$03)
    lda #$03
    sta $303A
    lda #$A0                 ; CFGR: IRQ mask=1, MS0=1 (fast multiplier!)
    sta $3037
    lda #$01                 ; CLSR: 21.47 MHz high-speed mode!
    sta $3038
    lda #$01                 ; SCBR: $01 -> framebuffer at $70:0400
    sta $3039

    ; ---- Configure PPU Mode 3 (BG1 8bpp 3DGS + BG2 4bpp CES HUD) ----
    lda #$03                 ; Mode 3, 8x8 tiles
    sta $2105
    lda #$70                 ; BG1 tilemap at VRAM word $7000 (32x32)
    sta $2107
    lda #$74                 ; BG2 tilemap at VRAM word $7400 (32x32)
    sta $2108
    lda #$60                 ; BG1 chr=$0000 (Buffer A), BG2 chr=$6000
    sta $210B
    lda #$03                 ; Enable BG1 + BG2 on main screen
    sta $212C
    stz $212D

    ; Set scroll: BG1/BG2 HOFS=0, VOFS=-1 ($FFFF) so tile row r aligns to Y=r*8!
    stz $210D : stz $210D
    lda #$FF : sta $210E : sta $210E
    stz $210F : stz $210F
    lda #$FF : sta $2110 : sta $2110

    ; Clear all 64 KB of VRAM ($0000..$7FFF words)
    lda #$80
    sta $2115
    rep #$20
    stz $2116
    lda #$1809
    sta $4300
    lda #ZeroWord
    sta $4302
    stz $4305                ; 65536 bytes
    sep #$20
    lda #$00
    sta $4304
    lda #$01
    sta $420B

    ; Upload BG2 4bpp HUD font + CES frame tiles (4352 bytes = 136 tiles) to VRAM $6000
    rep #$20
    lda #$6000
    sta $2116
    lda #$1801
    sta $4300
    lda #HudFontData
    sta $4302
    lda #4352
    sta $4305
    sep #$20
    lda #bank(HudFontData)
    sta $4304
    lda #$01
    sta $420B

    ; Build BG1 tilemap at VRAM word $7000 (20x16 column-major centered at col 6, row 6)
    rep #$20
    lda #$7000
    sta $2116
    ldx #$0400
    lda #$0140               ; Tile 320 (blank)
.bg1_clr:
    sta $2118
    dex
    bne .bg1_clr

    ldy #$0000
.bg1_row:
    tya
    clc
    adc #$0006
    asl : asl : asl : asl : asl
    clc
    adc #$0006
    adc #$7000
    sta $2116
    ldx #$0000
.bg1_col:
    txa
    asl : asl : asl : asl
    sta !TMP0
    tya
    clc
    adc !TMP0
    sta $2118
    inx
    cpx #$0014
    bne .bg1_col
    iny
    cpy #$0010
    bne .bg1_row

    ; Clear BG2 tilemap ($7400..$77FF) to transparent space tile 0 with priority 1
    lda #$7400
    sta $2116
    ldx #$0400
    lda #$2000
.bg2_clr:
    sta $2118
    dex
    bne .bg2_clr

    ; Draw static 1993 CES Tech-Demo banner, viewport frame, side specs, and controls
    jsr DrawStaticHud

    ; ---- Parse SPLATS.BIN Global Header at linear Bank $42:$0000 ----
    lda $420006
    sta !NUM_SCENES
    lda $42000E
    sta !DEF_CAMDIST
    sta !CUR_CAMDIST

    stz !TEL_SCENE
    stz !TEL_YAW
    stz !TEL_PITCH
    stz !RENDER_MODE
    lda #$0001
    sta !AUTO_ORBIT          ; Auto-turntable spin active on boot!
    stz !VR_BUF_IDX

    ; Load Specimen 01 metadata + upload 256-color CGRAM palette + Row 3 title
    jsr LoadActiveScene

    ; Enable NMI + Auto-Joypad Read ($4200 = $81)
    sep #$20
    lda #$81
    sta $4200

    ; ---- Render First Frame at exact (yaw=0, pitch=0) BEFORE unblanking ----
    jsr LaunchGsuFrame

    ; DMA full 20,480B framebuffer to VRAM Buffer A ($0000) while still in forced blank
    sep #$20
    lda #$80
    sta $2115
    rep #$20
    lda #$0000
    sta $2116
    lda #$1801
    sta $4300
    lda #$0400
    sta $4302
    lda #$5000               ; 20,480 bytes
    sta $4305
    sep #$20
    lda #$70
    sta $4304
    lda #$01
    sta $420B

    rep #$20
    lda #$0001
    sta !VR_BUF_IDX          ; next frame renders to Buffer B ($3000)
    inc !TEL_FRAMES
    lda !TEL_VBLANKS
    sta !PREV_VBL
    jsr UpdateHudStatsForcedBlank

    ; Turn screen ON (full brightness $0F) at next VBlank!
    jsr WaitVBlank
    sep #$20
    lda #$0F
    sta $2100

; ============================================================================
; MAIN REAL-TIME 3DGS RENDER LOOP
; ============================================================================
MainLoop:
    ; 1. Read joypad & update camera / mode / specimen
    jsr HandleJoypad

    ; 2. Advance auto-turntable spin AFTER boot frame 0 is displayed
    rep #$20
    lda !AUTO_ORBIT
    beq .no_auto
    lda !TEL_YAW
    clc
    adc #$0002
    and #$00FF
    sta !TEL_YAW
.no_auto:

    ; 3. Record start VBlank & launch SuperFX GSU-2 for next frame!
    rep #$20
    lda !TEL_VBLANKS
    sta !PREV_VBL
    jsr LaunchGsuFrame

    ; Pre-build HUD stats row in WRAM before Chunk 2 DMA flips the display!
    rep #$20
    inc !TEL_FRAMES
    lda !TEL_VBLANKS
    sec
    sbc !PREV_VBL
    clc
    adc #$0002               ; +2 VBlanks for upcoming 2-chunk DMA
    sta !TEL_LASTVBL
    cmp #$0001
    bcs .vbl_nz
    lda #$0001
.vbl_nz:
    sep #$20
    pha
    rep #$20
    lda.w #60
    sta $4204
    sep #$20
    pla
    sta $4206
    nop : nop : nop : nop : nop : nop : nop : nop
    rep #$20
    lda $4214
    sta !TEL_FPS
    jsr BuildHudStatsRow

    ; 4. Transfer 20,480B framebuffer from SRAM $70:0400 to inactive VRAM buffer,
    ;    swap BG1 display buffer + DMA 64B HUD row INSIDE Chunk 2 blanking window
    jsr DmaFramebufferAndSwap

    ; Toggle active back-buffer index (0 <-> 1)
    rep #$20
    lda !VR_BUF_IDX
    eor #$0001
    sta !VR_BUF_IDX

    jmp MainLoop

; ============================================================================
; LaunchGsuFrame: Write parameters to SRAM $70:0000.. and run SuperFX GSU-2!
; ============================================================================
LaunchGsuFrame:
    rep #$20
    lda !TEL_YAW
    sta $700000              ; V_YAW
    lda !TEL_PITCH
    sta $700002              ; V_PITCH
    lda !CUR_CAMDIST
    sta $700004              ; V_CAMDIST
    lda !CUR_NSPLATS
    sta $700006              ; V_NSPLATS
    lda !CUR_SPLOFF
    sta $700008              ; V_SPLOFF
    lda !CUR_SPLBANK
    sta $70000A              ; V_SPLBANK ($42 + high word of splats_offset)
    lda !RENDER_MODE
    sta $700048              ; V_RMODE (0=Gaussian Blend, 1=Point Cloud)

    ; Configure GSU-2 registers & give bus to GSU (RON=1, RAN=1)
    sep #$20
    lda #$01
    sta $3039                ; SCBR = $01 ($70:0400)
    lda #$A0
    sta $3037                ; CFGR = $A0 (fast mult, IRQ masked)
    lda #$01
    sta $3038                ; CLSR = $01 (21.47 MHz)
    lda #$01
    sta $3034                ; PBR = $01 (GSU code bank)
    lda #$1B                 ; SCMR: RON=1, RAN=1, HT=00 (128px), MD=11 (8bpp)
    sta $303A

    ; Execute GSU trigger + wait loop strictly from WRAM ($0200)!
    jsr WramRunGsuDest

    ; Back with RON=0, RAN=0! Read visible_count from SRAM $70:000C
    rep #$20
    lda $70000C
    sta !TEL_VISIBLE
    rts

; ============================================================================
; DmaFramebufferAndSwap: 2 x 10,240B V-IRQ blanked DMA + instant buffer flip!
; ============================================================================
DmaFramebufferAndSwap:
    rep #$20
    lda !VR_BUF_IDX
    bne .dst_b
    lda #$0000
    bra .have_dst
.dst_b:
    lda #$3000
.have_dst:
    sta !TMP0

    ; ---- Chunk 1: 10,240 bytes ($70:0400 -> VRAM TMP0) ----
    jsr WaitLine208Blank
    sep #$20
    lda #$80
    sta $2115
    rep #$20
    lda !TMP0
    sta $2116
    lda #$1801
    sta $4300
    lda #$0400
    sta $4302
    lda #$2800
    sta $4305
    sep #$20
    lda #$70
    sta $4304
    lda #$01
    sta $420B
    lda #$0F
    sta $2100

    ; ---- Chunk 2: 10,240 bytes ($70:2C00 -> VRAM TMP0 + $1400) + Swap + HUD ----
    jsr WaitLine208Blank
    sep #$20
    lda #$80
    sta $2115
    rep #$20
    lda !TMP0
    clc
    adc #$1400
    sta $2116
    lda #$1801
    sta $4300
    lda #$2C00
    sta $4302
    lda #$2800
    sta $4305
    sep #$20
    lda #$70
    sta $4304
    lda #$01
    sta $420B

    ; Flip display buffer & update Row 24 HUD while still blanked (~scanline 8)!
    lda !VR_BUF_IDX
    bne .show_buf_b
    lda #$60
    bra .set_bg12
.show_buf_b:
    lda #$63
.set_bg12:
    sta $210B
    jsr DmaHudStatsRow
    sep #$20
    lda #$0F
    sta $2100
    rts

WaitLine208Blank:
    rep #$20
    stz !IRQ_FLAG
    lda.w #208
    sta $4209
    sep #$20
    lda $4211
    lda #$A1                 ; NMI + V-IRQ + Auto-Joy
    sta $4200
    cli
.wait_irq:
    wai
    rep #$20
    lda !IRQ_FLAG
    beq .wait_irq
    sep #$20
    lda #$80                 ; Forced blank ON at scanline 208
    sta $2100
    lda #$81                 ; Disable V-IRQ
    sta $4200
    sei
    rts

WaitVBlank:
    rep #$20
    stz !NMI_FLAG
.wv_loop:
    wai
    lda !NMI_FLAG
    beq .wv_loop
    rts

; ============================================================================
; HandleJoypad: Poll SNES controller & update camera / render mode / specimen
;   $8000=B, $4000=Y, $2000=Select, $1000=Start,
;   $0800=Up, $0400=Down, $0200=Left, $0100=Right,
;   $0080=A, $0040=X, $0020=L, $0010=R
; ============================================================================
HandleJoypad:
    sep #$20
.wait_joy:
    lda $4212
    and #$01
    bne .wait_joy
    rep #$20
    lda $4218
    sta !JOY_CUR
    eor !JOY_PREV
    and !JOY_CUR
    sta !JOY_NEW
    lda !JOY_CUR
    sta !JOY_PREV

    ; Touching any D-pad direction ($0F00) smoothly hands control from auto-spin to user!
    lda !JOY_CUR
    and #$0F00
    beq .chk_l
    stz !AUTO_ORBIT

    ; Right ($0100): yaw += 3
    lda !JOY_CUR
    and #$0100
    beq .chk_left
    lda !TEL_YAW
    clc : adc #$0003
    and #$00FF
    sta !TEL_YAW
.chk_left:
    ; Left ($0200): yaw -= 3
    lda !JOY_CUR
    and #$0200
    beq .chk_up
    lda !TEL_YAW
    sec : sbc #$0003
    and #$00FF
    sta !TEL_YAW
.chk_up:
    ; Up ($0800): pitch += 2 (max +48)
    lda !JOY_CUR
    and #$0800
    beq .chk_down
    lda !TEL_PITCH
    clc : adc #$0002
    cmp.w #48
    bmi .set_p_up
    lda.w #48
.set_p_up:
    sta !TEL_PITCH
.chk_down:
    ; Down ($0400): pitch -= 2 (min -48)
    lda !JOY_CUR
    and #$0400
    beq .chk_l
    lda !TEL_PITCH
    sec : sbc #$0002
    cmp #$FFD0               ; -48
    bpl .set_p_dn
    lda #$FFD0
.set_p_dn:
    sta !TEL_PITCH
.chk_l:
    ; L ($0020): zoom in (cam_dist -= 512, min 12288)
    lda !JOY_CUR
    and #$0020
    beq .chk_r
    lda !CUR_CAMDIST
    sec : sbc #512
    cmp #12288
    bcs .set_z_in
    lda #12288
.set_z_in:
    sta !CUR_CAMDIST
.chk_r:
    ; R ($0010): zoom out (cam_dist += 512, max 26624)
    lda !JOY_CUR
    and #$0010
    beq .chk_start
    lda !CUR_CAMDIST
    clc : adc #512
    cmp #26624
    bcc .set_z_out
    lda #26624
.set_z_out:
    sta !CUR_CAMDIST
.chk_start:
    ; Start ($1000): toggle auto-turntable spin
    lda !JOY_NEW
    and #$1000
    beq .chk_b
    lda !AUTO_ORBIT
    eor #$0001
    sta !AUTO_ORBIT
.chk_b:
    ; B ($8000): reset camera to front (yaw=0, pitch=0, default cam_dist, manual)
    lda !JOY_NEW
    and #$8000
    beq .chk_x
    stz !TEL_YAW
    stz !TEL_PITCH
    lda !DEF_CAMDIST
    sta !CUR_CAMDIST
    stz !AUTO_ORBIT
.chk_x:
    ; X ($0040): toggle Splat-Center Point Cloud (PTS) vs Full Gaussian Blend (GAUS)!
    lda !JOY_NEW
    and #$0040
    beq .chk_select
    lda !RENDER_MODE
    eor #$0001
    sta !RENDER_MODE
.chk_select:
    ; Select ($2000): switch specimen!
    lda !JOY_NEW
    and #$2000
    beq .joy_done
    lda !TEL_SCENE
    inc a
    cmp !NUM_SCENES
    bcc .set_sc
    lda #$0000
.set_sc:
    sta !TEL_SCENE
    jsr WaitVBlank
    jsr LoadActiveScene
.joy_done:
    rts

; ============================================================================
; LoadActiveScene: Read specimen from $42:(16 + scene*32), upload CGRAM palette,
; and draw Row 3 specimen header: " 01 ARWING MK-II      0768 SPL"
; ============================================================================
LoadActiveScene:
    rep #$20
    lda !TEL_SCENE
    asl : asl : asl : asl : asl  ; scene * 32
    clc : adc.w #16
    tax

    lda $420010,x
    sta !CUR_NSPLATS
    lda $420014,x
    sta !CUR_PALOFF
    lda $420016,x
    clc : adc #$0042
    sta !CUR_PALBANK
    lda $420018,x
    sta !CUR_SPLOFF
    lda $42001A,x
    clc : adc #$0042
    sta !CUR_SPLBANK

    ; DMA 512 bytes (256 BGR555 colors) from CUR_PALBANK:CUR_PALOFF -> CGRAM $00
    sep #$20
    stz $2121
    rep #$20
    lda #$2200
    sta $4300
    lda !CUR_PALOFF
    sta $4302
    lda #512
    sta $4305
    sep #$20
    lda !CUR_PALBANK
    sta $4304
    lda #$01
    sta $420B

    ; Clear 32-tile staging buffer !HUD_ROW_BUF
    rep #$30
    ldx #$0000
.clr_trow:
    lda #$2000
    sta !HUD_ROW_BUF,x
    inx : inx
    cpx.w #64
    bne .clr_trow

    ; Cols 1..3: Specimen number "01:" / "02:" in gold ($2040)
    lda.w #('0'-$20)|$2040
    sta !HUD_ROW_BUF+2
    lda !TEL_SCENE
    inc a
    clc : adc.w #('0'-$20)
    ora #$2040
    sta !HUD_ROW_BUF+4
    lda.w #(':'-$20)|$2040
    sta !HUD_ROW_BUF+6

    ; Cols 5..20: Specimen ASCII name (16 bytes at $42:(16 + scene*32)) in white ($2000)
    lda !TEL_SCENE
    asl : asl : asl : asl : asl
    clc : adc.w #16
    tax
    ldy.w #10                ; col 5 = byte offset 10
    lda.w #16
    sta !TMP0
.name_lp:
    sep #$20
    lda $420000,x
    beq .name_done
    cmp #$20
    bcc .name_done
    sec : sbc #$20
    rep #$20
    and #$003F
    ora #$2000
    sta !HUD_ROW_BUF,y
    inx
    iny : iny
    dec !TMP0
    bne .name_lp
.name_done:

    ; Cols 23..30: 4-digit splat count + " SPL" (e.g. "0768 SPL") in white/gold!
    rep #$20
    lda !CUR_NSPLATS
    ldy.w #46                ; col 23 = byte offset 46
    jsr WriteDec4
    lda.w #('S'-$20)|$2040
    sta !HUD_ROW_BUF+56      ; col 28
    lda.w #('P'-$20)|$2040
    sta !HUD_ROW_BUF+58      ; col 29
    lda.w #('L'-$20)|$2040
    sta !HUD_ROW_BUF+60      ; col 30

    ; DMA 64 bytes -> BG2 tilemap Row 3 ($7400 + 3*32 = $7460)
    sep #$20
    lda #$80
    sta $2115
    rep #$20
    lda #$7460
    sta $2116
    lda #$1801
    sta $4300
    lda.w #!HUD_ROW_BUF
    sta $4302
    lda.w #64
    sta $4305
    sep #$20
    lda #$00
    sta $4304
    lda #$01
    sta $420B
    rts

; ============================================================================
; DrawStaticHud: 1993 Argonaut/Nintendo CES Tech-Demo Frame, Banner & Controls
; ============================================================================
DrawStaticHud:
    sep #$20
    lda #$80
    sta $2115
    rep #$20

    ; Row 2 ($7400 + 2*32 + 1 = $7441): Gold title banner "SUPER FX2  PROJECT GAUSS  1993"
    lda #$7441
    sta $2116
    ldx #$0000
.ban_lp:
    sep #$20
    lda HudBannerStr,x
    beq .ban_done
    sec : sbc #$20
    rep #$20
    and #$003F
    ora #$2040               ; gold color 2
    sta $2118
    inx
    bra .ban_lp
.ban_done:
    rep #$20

    ; Top viewport frame bar at row 5, cols 5..26 ($7400 + 5*32 + 5 = $74A5)
    lda #$74A5
    sta $2116
    lda #$2084               ; tile 132: top-left gold corner bracket
    sta $2118
    ldx.w #20
    lda #$2080               ; tile 128: top gray rail
.top_bar:
    sta $2118
    dex
    bne .top_bar
    lda #$2085               ; tile 133: top-right gold corner bracket
    sta $2118

    ; Bottom viewport frame bar at row 22, cols 5..26 ($7400 + 22*32 + 5 = $76C5)
    lda #$76C5
    sta $2116
    lda #$2086               ; tile 134: bottom-left gold corner bracket
    sta $2118
    ldx.w #20
    lda #$2081               ; tile 129: bottom gray rail
.bot_bar:
    sta $2118
    dex
    bne .bot_bar
    lda #$2087               ; tile 135: bottom-right gold corner bracket
    sta $2118

    ; Side vertical rails at rows 6..21, cols 5 and 26
    ldy.w #6
.side_lp:
    tya
    asl : asl : asl : asl : asl
    clc : adc #$7405         ; col 5
    sta $2116
    lda #$2082               ; tile 130: left gray rail
    sta $2118
    tya
    asl : asl : asl : asl : asl
    clc : adc #$741A         ; col 26
    sta $2116
    lda #$2083               ; tile 131: right gray rail
    sta $2118
    iny
    cpy.w #22
    bne .side_lp

    ; Subtle 1993 hardware spec badges in left margin (cols 1..4, rows 9, 11, 13, 15)
    lda #$7521               ; row 9, col 1: "GSU2"
    ldx #HudSide0 : jsr WriteStaticStrGold
    lda #$7561               ; row 11, col 1: "21MH"
    ldx #HudSide1 : jsr WriteStaticStrWhite
    lda #$75A1               ; row 13, col 1: "M3"
    ldx #HudSide2 : jsr WriteStaticStrGold
    lda #$75E1               ; row 15, col 1: "8BPP"
    ldx #HudSide3 : jsr WriteStaticStrWhite

    ; Right margin CES demo badges (cols 27..30, rows 9, 11, 13, 15)
    lda #$753B               ; row 9, col 27: "3DGS"
    ldx #HudSide4 : jsr WriteStaticStrGold
    lda #$757B               ; row 11, col 27: "Q214"
    ldx #HudSide5 : jsr WriteStaticStrWhite
    lda #$75BB               ; row 13, col 27: "PLOT"
    ldx #HudSide6 : jsr WriteStaticStrGold
    lda #$75FB               ; row 15, col 27: "CES"
    ldx #HudSide7 : jsr WriteStaticStrWhite

    ; Controls legend at row 25, col 1 ($7400 + 25*32 + 1 = $7721)
    lda #$7721
    ldx #HudCtrlStr : jsr WriteStaticStrGold
    rts

; Write null-terminated string at X to VRAM word addr A (gold $2040 / white $2000)
WriteStaticStrGold:
    sta $2116
    lda #$2040
    bra WriteStaticStrCommon
WriteStaticStrWhite:
    sta $2116
    lda #$2000
WriteStaticStrCommon:
    sta !TMP0
.ws_lp:
    sep #$20
    lda $0000,x
    beq .ws_done
    sec : sbc #$20
    rep #$20
    and #$003F
    ora !TMP0
    sta $2118
    inx
    bra .ws_lp
.ws_done:
    rep #$20
    rts

; ============================================================================
; BuildHudStatsRow & DmaHudStatsRow: Row 24 live telemetry
; "FPS:08 Y:000 P:+00 Z:25 GAUS"  (or "PTS " in Point Cloud mode!)
; ============================================================================
BuildHudStatsRow:
    rep #$30
    ldx #$0000
.clr_srow:
    lda #$2000
    sta !HUD_ROW_BUF,x
    inx : inx
    cpx.w #64
    bne .clr_srow

    ; Copy template string at col 1 (byte offset 2)
    ldx #$0000
    ldy #$0002
.tmpl_lp:
    sep #$20
    lda HudStatsTmpl,x
    beq .fill_nums
    sec : sbc #$20
    rep #$20
    and #$003F
    ora #$2000
    sta !HUD_ROW_BUF,y
    inx
    iny : iny
    bra .tmpl_lp

.fill_nums:
    ; FPS (2 digits) at col 5 (byte offset 10)
    rep #$20
    lda !TEL_FPS
    ldy.w #10
    jsr WriteDec2

    ; YAW (3 digits) at col 10 (byte offset 20)
    lda !TEL_YAW
    ldy.w #20
    jsr WriteDec3

    ; PITCH (sign + 2 digits) at col 16 (byte offset 32)
    lda !TEL_PITCH
    bpl .p_pos
    eor #$FFFF : inc a
    pha
    lda.w #('-'-$20)|$2000
    sta !HUD_ROW_BUF+32
    pla
    bra .p_num
.p_pos:
    pha
    lda.w #('+'-$20)|$2000
    sta !HUD_ROW_BUF+32
    pla
.p_num:
    ldy.w #34
    jsr WriteDec2

    ; ZOOM (2 digits: cam_dist >> 10, approx 12..26 for 1.5..3.25) at col 22 (byte offset 44)
    lda !CUR_CAMDIST
    lsr : lsr : lsr : lsr : lsr : lsr : lsr : lsr : lsr : lsr ; / 1024 (20480 -> 20)
    ldy.w #44
    jsr WriteDec2

    ; Mode tag at cols 26..29 (byte offset 52): "GAUS" (gold) or "PTS " (white)
    lda !RENDER_MODE
    bne .mode_pts
    lda.w #('G'-$20)|$2040 : sta !HUD_ROW_BUF+52
    lda.w #('A'-$20)|$2040 : sta !HUD_ROW_BUF+54
    lda.w #('U'-$20)|$2040 : sta !HUD_ROW_BUF+56
    lda.w #('S'-$20)|$2040 : sta !HUD_ROW_BUF+58
    rts
.mode_pts:
    lda.w #('P'-$20)|$2040 : sta !HUD_ROW_BUF+52
    lda.w #('T'-$20)|$2040 : sta !HUD_ROW_BUF+54
    lda.w #('S'-$20)|$2040 : sta !HUD_ROW_BUF+56
    lda.w #(' '-$20)|$2000 : sta !HUD_ROW_BUF+58
    rts

WriteDec4:
    ldx.w #1000 : jsr WriteDigit
WriteDec3:
    ldx.w #100  : jsr WriteDigit
WriteDec2:
    ldx.w #10   : jsr WriteDigit
    clc : adc.w #('0'-$20)
    ora #$2000
    sta !HUD_ROW_BUF,y
    iny : iny
    rts

WriteDigit:
    stx !TMP1
    ldx #$0000
.wd_lp:
    cmp !TMP1
    bcc .wd_done
    sec : sbc !TMP1
    inx
    bra .wd_lp
.wd_done:
    pha
    txa
    clc : adc.w #('0'-$20)
    ora #$2000
    sta !HUD_ROW_BUF,y
    iny : iny
    pla
    rts

UpdateHudStatsForcedBlank:
    jsr BuildHudStatsRow
DmaHudStatsRow:
    sep #$20
    lda #$80
    sta $2115
    rep #$20
    lda #$7700               ; BG2 tilemap Row 24 ($7400 + 24*32 = $7700)
    sta $2116
    lda #$1801
    sta $4300
    lda.w #!HUD_ROW_BUF
    sta $4302
    lda.w #64
    sta $4305
    sep #$20
    lda #$00
    sta $4304
    lda #$01
    sta $420B
    rts

; ---- Constant Strings & Data ----
ZeroWord:
    dw $0000
HudBannerStr:
    db "SUPER FX2 // 2026 RELICS  1993", 0
HudStatsTmpl:
    db "FPS:00 Y:000 P:+00 Z:20       ", 0
HudCtrlStr:
    db "DPAD:ORB L/R:ZM X:PTS SEL:NEXT", 0
HudSide0: db "GSU2", 0
HudSide1: db "21MH", 0
HudSide2: db " M3 ", 0
HudSide3: db "8BPP", 0
HudSide4: db "3DGS", 0
HudSide5: db "2026", 0
HudSide6: db "PLOT", 0
HudSide7: db "1993", 0

; ============================================================================
; Relocatable WRAM Routines (copied to $7E:0200 — runs while SuperFX RON=1!)
; ============================================================================
WramCodeSrc:
base $0200
WramNmiDest:
    php
    rep #$30
    pha
    sep #$20
    lda $4210
    rep #$20
    inc !TEL_VBLANKS
    lda #$0001
    sta !NMI_FLAG
    pla
    plp
    rti

WramRunGsuDest:
    rep #$20
    lda #$8000
    sta $301E
    sep #$20
.wait_gsu:
    lda $3030                ; SFR bit 5 ($20) = G (GSU Running)
    and #$20
    bne .wait_gsu
    lda #$03                 ; RON=0, RAN=0, HT=00, MD=11
    sta $303A
    rts
base off
WramCodeEnd:

; Include 4bpp HUD font + CES frame tiles (4352 bytes = 136 tiles) in Bank $00
HudFontData:
    incbin "../out/hud_font.bin"

; ============================================================================
; Bank $01: SuperFX GSU-2 3D Gaussian Splatting Engine ($01:8000)
; ============================================================================
incsrc "gsu_3dgs.asm"

; ============================================================================
; Bank $02..$03 (File $10000 = GSU Linear Bank $41:$0000): ROM LUTs
; ============================================================================
org $028000
    incbin "../out/luts.bin"

; ============================================================================
; Bank $04..$07 (File $20000..$3FFFF = GSU Linear Banks $42..$43): SPLATS.BIN
; (Patched cleanly at file offset $20000 by build.py with checksum recompute!)
; ============================================================================
org $07FFFF
    db $00
