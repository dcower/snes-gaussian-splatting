; ============================================================================
; SNES + SuperFX (GSU-2) Real-Time 3D Gaussian Splatting ROM
; ============================================================================
; Main CPU: Ricoh 5A22 (65C816 @ 3.58 MHz)
; Coprocessor: SuperFX GSU-2 @ 21.47 MHz (src/gsu_3dgs.asm)
; Display: Mode 3 (BG1 = 8bpp 160x128 3DGS framebuffer double-buffered in VRAM,
;                  BG2 = 4bpp crisp retro HUD overlay)
; Controls:
;   D-Pad      : Orbit camera (Yaw / Pitch)
;   L / R      : Zoom in / out
;   Select / X : Switch 3DGS scene
;   Start      : Reset camera to (yaw=0, pitch=0)
;   A          : Toggle gentle auto-orbit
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

; Telemetry block ($0010..$001F — read by snes_runner for exact FPS verification)
!TEL_VBLANKS = $10      ; total 60Hz VBlanks elapsed
!TEL_FRAMES  = $12      ; total 3DGS frames rendered by GSU-2
!TEL_LASTVBL = $14      ; VBlanks taken by last frame
!TEL_YAW     = $16      ; current yaw (0..255)
!TEL_PITCH   = $18      ; current pitch (-48..+48)
!TEL_SCENE   = $1A      ; current scene index
!TEL_VISIBLE = $1C      ; visible splats last frame
!TEL_FPS     = $1E      ; integer FPS estimate for HUD

!JOY_PREV    = $20      ; previous joypad state (edge detection)
!JOY_NEW     = $22      ; newly pressed buttons
!NUM_SCENES  = $24      ; from SPLATS.BIN header
!CUR_NSPLATS = $26      ; active scene splat count
!CUR_SPLOFF  = $28      ; active scene splats byte offset in bank $42
!CUR_PALOFF  = $2A      ; active scene palette byte offset in bank $42
!DEF_CAMDIST = $2C      ; default cam_dist from SPLATS.BIN header
!CUR_CAMDIST = $2E      ; current cam_dist (L/R zoom)
!AUTO_ORBIT  = $30      ; 0 = off (default), 1 = auto-rotate yaw
!PREV_VBL    = $32      ; vblank count at start of frame
!FPS_VBL_ACC = $34      ; vblanks accumulator for 1-sec FPS
!FPS_FRM_ACC = $36      ; frames accumulator for 1-sec FPS
!HUD_ROW_BUF = $0300    ; 64-byte (32-tile) staging buffer in WRAM for HUD row DMA

; ---- SNES SuperFX LoROM Header ($00:FFB0..$00:FFFF) ----
org $00FFB0
    db "01"                  ; Maker code
    db "3DGS"                ; Game code
    db 0,0,0,0,0,0           ; Reserved
    db $00                   ; Expansion Flash size (none)
    db $06                   ; Expansion RAM size: 64 KB ($70:0000-$70:FFFF)
    db $00, $00              ; Special version, chipset subtype

org $00FFC0
    db "SNES SUPERFX 3DGS    " ; 21-byte title
    db $20                   ; Slow LoROM
    db $15                   ; SuperFX + RAM + Battery
    db $08                   ; ROM size: 256 KB
    db $00                   ; Standard RAM size (0; SuperFX uses $FFBD)
    db $01                   ; USA / NTSC 60 Hz
    db $33                   ; Extended header valid
    db $00                   ; Version 1.0
    dw $0000, $FFFF          ; Checksum complement & checksum (patched by asar/build.py)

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
    ; (While RON=1, SuperFX redirects $FFEA -> $0108 in WRAM!)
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

    ; ---- Configure PPU Mode 3 (BG1 8bpp 3DGS + BG2 4bpp HUD) ----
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

    ; Clear all 64 KB of VRAM ($0000..$7FFF words) via DMA fixed-source 0
    lda #$80
    sta $2115
    rep #$20
    stz $2116
    lda #$1809               ; Fixed source word write to $2118
    sta $4300
    lda #ZeroWord
    sta $4302
    stz $4305                ; 65536 bytes!
    sep #$20
    lda #$00
    sta $4304
    lda #$01
    sta $420B

    ; Upload BG2 4bpp HUD font (4224 bytes = 132 tiles) to VRAM word $6000
    rep #$20
    lda #$6000
    sta $2116
    lda #$1801
    sta $4300
    lda #HudFontData
    sta $4302
    lda #4224
    sta $4305
    sep #$20
    lda #bank(HudFontData)
    sta $4304
    lda #$01
    sta $420B

    ; Build BG1 tilemap at VRAM word $7000:
    ; Fill 32x32 with blank tile 320 ($0140), then fill 20x16 centered at (col=6, row=6)
    ; with column-major SuperFX tile indices: tile = col_idx * 16 + row_idx!
    rep #$20
    lda #$7000
    sta $2116
    ldx #$0400
    lda #$0140               ; Tile 320 (blank in both Buffer A & Buffer B!)
.bg1_clr:
    sta $2118
    dex
    bne .bg1_clr

    ldy #$0000               ; row_idx = 0..15
.bg1_row:
    tya
    clc
    adc #$0006               ; screen row 6..21 -> Y = 48..175
    asl : asl : asl : asl : asl
    clc
    adc #$0006               ; screen col 6..25 -> X = 48..207
    adc #$7000
    sta $2116
    ldx #$0000               ; col_idx = 0..19
.bg1_col:
    txa
    asl : asl : asl : asl    ; col_idx * 16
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

    ; Clear BG2 tilemap ($7400..$77FF) to space tile 0 (with high priority bit $2000)
    lda #$7400
    sta $2116
    ldx #$0400
    lda #$2000               ; tile 0 (' '), priority 1 (above BG1)
.bg2_clr:
    sta $2118
    dex
    bne .bg2_clr

    ; Draw static HUD frame & control legend on BG2 (during forced blank)
    jsr DrawStaticHud

    ; ---- Parse SPLATS.BIN Global Header at linear Bank $42:$0000 ----
    ; Offset 6: num_scenes (u16), Offset 14: cam_dist (u16)
    lda $420006
    sta !NUM_SCENES
    lda $42000E
    sta !DEF_CAMDIST
    sta !CUR_CAMDIST

    stz !TEL_SCENE
    stz !TEL_YAW
    stz !TEL_PITCH
    stz !AUTO_ORBIT
    stz !VR_BUF_IDX

    ; Load Scene 0 metadata + upload 256-color CGRAM palette + HUD title
    jsr LoadActiveScene

    ; Enable NMI + Auto-Joypad Read ($4200 = $81)
    sep #$20
    lda #$81
    sta $4200

    ; ---- Render First Frame BEFORE turning screen ON (instant clean frame!) ----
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
    ; 1. Read joypad & update camera / scene
    jsr HandleJoypad

    ; 2. Record start VBlank & launch SuperFX GSU-2 for next frame!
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

    ; 3. Transfer 20,480B framebuffer from SRAM $70:0400 to inactive VRAM buffer,
    ;    swap BG1 display buffer + DMA 64B HUD row INSIDE Chunk 2 blanking window
    ;    (ZERO extra VBlank wasted, ZERO tearing!)
    jsr DmaFramebufferAndSwap

    ; Toggle active back-buffer index (0 <-> 1)
    rep #$20
    lda !VR_BUF_IDX
    eor #$0001
    sta !VR_BUF_IDX

    ; Optional auto-orbit
    lda !AUTO_ORBIT
    beq .no_auto
    lda !TEL_YAW
    clc
    adc #$0002
    and #$00FF
    sta !TEL_YAW
.no_auto:
    jmp MainLoop

; ============================================================================
; LaunchGsuFrame: Write parameters to SRAM $70:0000..$70:000B and run GSU-2!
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
    lda #$0042
    sta $70000A              ; V_SPLBANK = $42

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
    ; Compute VRAM word destination: Buffer A = $0000, Buffer B = $3000
    rep #$20
    lda !VR_BUF_IDX
    bne .dst_b
    lda #$0000
    bra .have_dst
.dst_b:
    lda #$3000
.have_dst:
    sta !TMP0                ; TMP0 = VRAM word base ($0000 or $3000)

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
    lda #$2800               ; 10,240 bytes
    sta $4305
    sep #$20
    lda #$70
    sta $4304
    lda #$01
    sta $420B                ; DMA chunk 1!
    lda #$0F
    sta $2100                ; Unblank (at scanline ~8, before HUD row 3 Y=24!)

    ; ---- Chunk 2: 10,240 bytes ($70:2C00 -> VRAM TMP0 + $1400) + Swap + HUD ----
    jsr WaitLine208Blank
    sep #$20
    lda #$80
    sta $2115
    rep #$20
    lda !TMP0
    clc
    adc #$1400               ; +5120 words = +10,240 bytes
    sta $2116
    lda #$1801
    sta $4300
    lda #$2C00               ; $0400 + $2800
    sta $4302
    lda #$2800               ; 10,240 bytes
    sta $4305
    sep #$20
    lda #$70
    sta $4304
    lda #$01
    sta $420B                ; DMA chunk 2!

    ; Flip display to newly completed buffer & DMA 64B HUD stats while still blanked (~scanline 8)!
    lda !VR_BUF_IDX
    bne .show_buf_b
    lda #$60                 ; Display Buffer A ($0000), BG2=$6000
    bra .set_bg12
.show_buf_b:
    lda #$63                 ; Display Buffer B ($3000), BG2=$6000
.set_bg12:
    sta $210B
    jsr DmaHudStatsRow
    sep #$20
    lda #$0F
    sta $2100                ; Unblank cleanly before row 3 (Y=24)!
    rts

; Wait until scanline 208 via V-IRQ, then immediately enable forced blank ($2100=$80)
WaitLine208Blank:
    rep #$20
    stz !IRQ_FLAG
    lda.w #208
    sta $4209                ; VTIME = 208
    sep #$20
    lda $4211                ; Clear pending IRQ
    lda #$A1                 ; Enable NMI ($80) + V-IRQ ($20) + Auto-Joy ($01)
    sta $4200
    cli
.wait_irq:
    wai
    rep #$20
    lda !IRQ_FLAG
    beq .wait_irq
    sep #$20
    lda #$80
    sta $2100                ; Forced blank ON at scanline 208!
    lda #$81                 ; Disable V-IRQ (keep NMI + Auto-Joy)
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
; HandleJoypad: Poll SNES controller & update yaw/pitch/zoom/scene
; SNES $4218/$4219 bitmask (16-bit):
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
    ; Start ($1000): reset camera
    lda !JOY_NEW
    and #$1000
    beq .chk_a
    stz !TEL_YAW
    stz !TEL_PITCH
    lda !DEF_CAMDIST
    sta !CUR_CAMDIST
    stz !AUTO_ORBIT
.chk_a:
    ; A ($0080): toggle auto-orbit
    lda !JOY_NEW
    and #$0080
    beq .chk_scene
    lda !AUTO_ORBIT
    eor #$0001
    sta !AUTO_ORBIT
.chk_scene:
    ; Select ($2000) or X ($0040): switch scene!
    lda !JOY_NEW
    and #$2040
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
; LoadActiveScene: Read scene dir from $42:(16 + scene*32), upload CGRAM palette
; and update HUD title bar (called during forced blank or VBlank)
; ============================================================================
LoadActiveScene:
    rep #$20
    lda !TEL_SCENE
    asl : asl : asl : asl : asl  ; scene * 32
    clc : adc.w #16
    tax                          ; X = byte offset of scene entry in Bank $42

    ; Read num_splats (+16), palette_offset (+20), splats_offset (+24)
    lda $420010,x
    sta !CUR_NSPLATS
    lda $420014,x
    sta !CUR_PALOFF
    lda $420018,x
    sta !CUR_SPLOFF

    ; DMA 512 bytes (256 BGR555 colors) from $42:CUR_PALOFF -> CGRAM $00
    sep #$20
    stz $2121
    rep #$20
    lda #$2200               ; DMA0: byte write to $2122 (CGRAM)
    sta $4300
    lda !CUR_PALOFF
    sta $4302
    lda #512
    sta $4305
    sep #$20
    lda #$42
    sta $4304
    lda #$01
    sta $420B

    ; Build top HUD row (Row 3: "SUPERFX 3DGS  [SCENE NAME      ]") into !HUD_ROW_BUF
    ; Fill 32 tiles in !HUD_ROW_BUF ($0300..$033F)
    rep #$30
    ldx #$0000
.clr_trow:
    lda #$2000               ; space
    sta !HUD_ROW_BUF,x
    inx : inx
    cpx.w #64
    bne .clr_trow

    ; Cols 1..13: "SUPERFX 3DGS" in gold ($2040)
    ldx #$0000
    ldy #$0002               ; col 1 = byte offset 2
.wr_pfx:
    sep #$20
    lda HudPrefixStr,x
    beq .wr_name
    sec : sbc #$20
    rep #$20
    and #$003F
    ora #$2040               ; gold color 2
    sta !HUD_ROW_BUF,y
    inx
    iny : iny
    bra .wr_pfx

.wr_name:
    ; Scene name (16 ASCII bytes at $42:(16 + scene*32)) at cols 15..30 in white ($2000)
    rep #$20
    lda !TEL_SCENE
    asl : asl : asl : asl : asl
    clc : adc.w #16
    tax                      ; X = scene name offset in bank $42
    ldy.w #30                ; col 15 = byte offset 30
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
    ora #$2000               ; white color 1
    sta !HUD_ROW_BUF,y
    inx
    iny : iny
    dec !TMP0
    bne .name_lp
.name_done:

    ; DMA 64 bytes of !HUD_ROW_BUF -> BG2 tilemap Row 3 ($7400 + 3*32 = $7460)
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
; DrawStaticHud: Viewport frame border (rows 5 & 22) + controls (row 25)
; ============================================================================
DrawStaticHud:
    sep #$20
    lda #$80
    sta $2115
    rep #$20

    ; Top frame bar at row 5, cols 5..26 ($7400 + 5*32 + 5 = $74A5)
    lda #$74A5
    sta $2116
    lda #$2082               ; corner dot (tile 130)
    sta $2118
    ldx.w #20
    lda #$2080               ; horiz rule (tile 128)
.top_bar:
    sta $2118
    dex
    bne .top_bar
    lda #$2082
    sta $2118

    ; Bottom frame bar at row 22, cols 5..26 ($7400 + 22*32 + 5 = $76C5)
    lda #$76C5
    sta $2116
    lda #$2082
    sta $2118
    ldx.w #20
    lda #$2080
.bot_bar:
    sta $2118
    dex
    bne .bot_bar
    lda #$2082
    sta $2118

    ; Side vertical bars at rows 6..21, cols 5 and 26
    ldy.w #6
.side_lp:
    tya
    asl : asl : asl : asl : asl
    clc : adc #$7405         ; col 5
    sta $2116
    lda #$2081               ; vert rule (tile 129)
    sta $2118
    tya
    asl : asl : asl : asl : asl
    clc : adc #$741A         ; col 26
    sta $2116
    lda #$2081
    sta $2118
    iny
    cpy.w #22
    bne .side_lp

    ; Controls legend at row 25, col 1 ($7400 + 25*32 + 1 = $7721)
    lda #$7721
    sta $2116
    ldx #$0000
.ctrl_lp:
    sep #$20
    lda HudCtrlStr,x
    beq .ctrl_done
    sec : sbc #$20
    rep #$20
    and #$003F
    ora #$2040               ; gold
    sta $2118
    inx
    bra .ctrl_lp
.ctrl_done:
    rep #$20
    rts

; ============================================================================
; BuildHudStatsRow & DmaHudStatsRow: Row 24 live stats
; "SPL:0768  FPS:12  Y:000 P:+00"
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
    ; SPL (4 digits) at col 5 (byte offset 10)
    rep #$20
    lda !CUR_NSPLATS
    ldy.w #10
    jsr WriteDec4

    ; FPS (2 digits) at col 15 (byte offset 30)
    lda !TEL_FPS
    ldy.w #30
    jsr WriteDec2

    ; YAW (3 digits) at col 21 (byte offset 42)
    lda !TEL_YAW
    ldy.w #42
    jsr WriteDec3

    ; PITCH (sign + 2 digits) at col 27 (byte offset 54)
    lda !TEL_PITCH
    bpl .p_pos
    eor #$FFFF : inc a
    pha
    lda.w #('-'-$20)|$2000
    sta !HUD_ROW_BUF+54
    pla
    bra .p_num
.p_pos:
    pha
    lda.w #('+'-$20)|$2000
    sta !HUD_ROW_BUF+54
    pla
.p_num:
    ldy.w #56
    jsr WriteDec2
    rts

; Write A (unsigned) as 4/3/2 decimal digits into !HUD_ROW_BUF at byte offset Y
WriteDec4:
    ldx.w #1000 : jsr WriteDigit
WriteDec3:
    ldx.w #100  : jsr WriteDigit
WriteDec2:
    ldx.w #10   : jsr WriteDigit
    ; Units digit in A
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
HudPrefixStr:
    db "SUPERFX 3DGS", 0
HudStatsTmpl:
    db "SPL:0000  FPS:00  Y:000 P:+00", 0
HudCtrlStr:
    db "DPAD:ORB L/R:ZM X/SEL:SC A:AU", 0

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
    lda $4210                ; Acknowledge NMI while RON=1
    rep #$20
    inc !TEL_VBLANKS
    lda #$0001
    sta !NMI_FLAG
    pla
    plp
    rti

WramRunGsuDest:
    ; Launch GSU-2 at $01:8000 by writing R15 ($301E-$301F)
    rep #$20
    lda #$8000
    sta $301E
    sep #$20
.wait_gsu:
    lda $3030                ; SFR bit 5 ($20) = G (GSU Running)
    and #$20
    bne .wait_gsu
    ; GSU hit STOP! Release Cart ROM & Cart RAM back to 65C816
    lda #$03                 ; RON=0, RAN=0, HT=00, MD=11
    sta $303A
    rts
base off
WramCodeEnd:

; Include 4bpp HUD font (4224 bytes) in Bank $00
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
; (Patched cleanly at file offset $20000 by build.py so >32KB SPLATS.BIN
;  never crosses an asar LoROM bank boundary, with full checksum recompute!)
; ============================================================================
org $07FFFF
    db $00
