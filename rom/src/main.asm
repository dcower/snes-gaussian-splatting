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
!HDMA_EN     = $3A      ; $1E when WRAM CGRAM HDMA active, $00 during V-IRQ DMA
!ZOOM_PIP    = $3C      ; active right-rail zoom meter row (0..7)
!TEL_VFX_MODE = $3E     ; displayed VFX mode (0..6, synced at buffer flip!)
!TEL_VFX_PH  = $40      ; displayed VFX phase (0..255, synced at buffer flip!)
!VFX_MODE    = $42      ; next/active VFX mode (0=OFF, 1..6=VFX)
!VFX_PHASE   = $44      ; next/active VFX phase (0..255)
!NEXT_SCENE  = $46      ; (TEL_SCENE + 1) % NUM_SCENES (MORPH target)
!NEXT_NSPLATS = $48     ; Scene B splat count
!NEXT_SPLOFF = $4A      ; Scene B splats offset
!NEXT_SPLBANK = $4C     ; Scene B splats bank
!NEXT_PALOFF = $4E      ; Scene B palette offset
!NEXT_PALBANK = $50     ; Scene B palette bank
!CUR_PAL_SC  = $52      ; scene index currently loaded in CGRAM
!WANT_PAL_SC = $54      ; scene index palette wanted on next display flip
!ACT_PALOFF  = $56      ; active palette offset for BuildHdmaPalTables
!ACT_PALBANK = $58      ; active palette bank for BuildHdmaPalTables
!BUF_A_MINTX = $5A      ; dirty min tile col currently in VRAM Buffer A (0..19; 20=empty)
!BUF_A_MAXTX = $5C      ; dirty max tile col currently in VRAM Buffer A (0..19; -1=empty)
!BUF_B_MINTX = $5E      ; dirty min tile col currently in VRAM Buffer B (0..19; 20=empty)
!BUF_B_MAXTX = $60      ; dirty max tile col currently in VRAM Buffer B (0..19; -1=empty)
!DMA_MINTX   = $62      ; start tile col for current frame's VRAM DMA
!DMA_NCOLS   = $64      ; number of tile cols to DMA (0..20; <=10 fits in 1 VBlank!)
!DMA_C1      = $66      ; Chunk 1 column count when DMA_NCOLS > 10
!HUD_ROW_BUF = $0300    ; 64-byte (32-tile) staging buffer in WRAM for HUD DMA
!SCENE_PAL12 = $0340    ; 24-byte copy of active scene CGRAM 4..15 for HDMA restore
!HDMA_CH1    = $0400    ; 64B WRAM HDMA table for CGRAM 4..6 (Channel 1)
!HDMA_CH2    = $0440    ; 64B WRAM HDMA table for CGRAM 7..9 (Channel 2)
!HDMA_CH3    = $0480    ; 64B WRAM HDMA table for CGRAM 10..12 (Channel 3)
!HDMA_CH4    = $04C0    ; 64B WRAM HDMA table for CGRAM 13..15 (Channel 4)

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
    jmp WramNmiDest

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

    ; Upload BG2 4bpp HUD font + 1993 SuperFX chrome & SNES button tiles (8192 bytes = 256 tiles) to VRAM $6000
    rep #$20
    lda #$6000
    sta $2116
    lda #$1801
    sta $4300
    lda #HudFontData
    sta $4302
    lda #8192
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
    stz !VFX_MODE
    stz !VFX_PHASE
    stz !TEL_VFX_MODE
    stz !TEL_VFX_PH
    lda #$0001
    sta !AUTO_ORBIT          ; Auto-turntable spin active on boot!
    stz !VR_BUF_IDX

    ; Load Specimen 01 metadata + upload 256-color CGRAM palette + Row 3 title + WRAM HDMA tables
    jsr InitHdmaRegs
    jsr LoadActiveScene

    ; Enable NMI + Auto-Joypad Read ($4200 = $81)
    sep #$20
    lda #$81
    sta $4200

    ; ---- Initialize SuperFX SRAM one-time INV_Z_LUT copy & full-frame dirty state ----
    rep #$20
    lda #$0000
    sta $700090              ; V_INVZ_RDY = 0 (Block 0 copies INV_Z_LUT once on Frame 0!)
    sta $700092              ; V_MIN_Z = 0
    sta $700096              ; V_MIN_TX = 0
    sta $70009A              ; V_MIN_TY = 0
    lda.w #255
    sta $700094              ; V_MAX_Z = 255
    lda.w #19
    sta $700098              ; V_MAX_TX = 19
    lda.w #15
    sta $70009C              ; V_MAX_TY = 15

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

    ; Seed double-buffer dirty column trackers (Buffer A has Frame 0; Buffer B is all-zero!)
    rep #$20
    lda $700096
    sta !BUF_A_MINTX
    lda $700098
    sta !BUF_A_MAXTX
    lda.w #20
    sta !BUF_B_MINTX
    lda #$FFFF
    sta !BUF_B_MAXTX

    lda #$0001
    sta !VR_BUF_IDX          ; next frame renders to Buffer B ($3000)
    inc !TEL_FRAMES
    lda !TEL_VBLANKS
    sta !PREV_VBL
    jsr UpdateHudStatsForcedBlank

    ; Turn screen ON (full brightness $0F) + WRAM CGRAM HDMA ($1E) at next VBlank!
    sep #$20
    lda #$1E
    sta !HDMA_EN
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

    ; 2. Advance auto-turntable spin & VFX phase AFTER boot frame 0 is displayed
    rep #$20
    lda !AUTO_ORBIT
    beq .no_auto
    lda !TEL_YAW
    clc
    adc #$0002
    and #$00FF
    sta !TEL_YAW
.no_auto:
    lda !VFX_MODE
    beq .no_vfx_adv
    lda !VFX_PHASE
    clc
    adc #$0004
    and #$00FF
    sta !VFX_PHASE
.no_vfx_adv:
    ; Compute desired display palette ID (0..3 = scene pal; 4..7 = PAL_MORPH[scene]!)
    lda !VFX_MODE
    cmp #$0006
    bne .pal_sc_norm
    lda !TEL_SCENE
    ora #$0004               ; Zero-swap dual-palette PAL_MORPH[scene] for entire morph!
    bra .pal_sc_ok
.pal_sc_norm:
    lda !TEL_SCENE
.pal_sc_ok:
    sta !WANT_PAL_SC

    ; 3. Record start VBlank & launch SuperFX GSU-2 for next frame!
    rep #$20
    lda !TEL_VBLANKS
    sta !PREV_VBL
    jsr LaunchGsuFrame

    ; Compute dirty column range for target VRAM buffer (<=10 cols -> 1 VBlank DMA!)
    jsr ComputeDirtyDma

    ; Pre-build HUD stats row in WRAM before DMA flips the display!
    rep #$20
    inc !TEL_FRAMES
    lda !TEL_VBLANKS
    sec
    sbc !PREV_VBL
    ldx !DMA_NCOLS
    cpx.w #11
    bcc .dma_1vbl
    clc
    adc #$0002               ; +2 VBlanks for 2-chunk DMA (11..20 cols)
    bra .vbl_set
.dma_1vbl:
    clc
    adc #$0001               ; +1 VBlank for single-chunk dirty DMA (<=10 cols)!
.vbl_set:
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
    lda !VFX_MODE
    sta $700070              ; V_VFX_MODE (0=OFF, 1..6=VFX)
    lda !VFX_PHASE
    sta $700072              ; V_VFX_PHASE (0..255)
    lda !TEL_SCENE
    sta $700074              ; V_SCENE_IDX (0..3 for LIGHT_REMAP)
    lda !NEXT_NSPLATS
    sta $700076              ; V_NSPLATS_B (MORPH)
    lda !NEXT_SPLOFF
    sta $700078              ; V_SPLOFF_B (MORPH)
    lda !NEXT_SPLBANK
    sta $70007A              ; V_SPLBANK_B (MORPH)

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
; ComputeDirtyDma: Union current frame's dirty X tile cols ($70:0096..98) with
; the target VRAM buffer's previous dirty cols -> !DMA_MINTX, !DMA_NCOLS (0..20)
; ============================================================================
ComputeDirtyDma:
    rep #$20
    lda $700096              ; cur_min_tx (0..19; 20 if empty)
    sta !TMP0
    lda $700098              ; cur_max_tx (0..19; $FFFF if empty)
    sta !TMP1

    lda !VR_BUF_IDX
    bne .cd_buf_b
    lda !BUF_A_MINTX
    sta !TMP2
    lda !BUF_A_MAXTX
    sta !TMP3
    lda !TMP0 : sta !BUF_A_MINTX
    lda !TMP1 : sta !BUF_A_MAXTX
    bra .cd_union
.cd_buf_b:
    lda !BUF_B_MINTX
    sta !TMP2
    lda !BUF_B_MAXTX
    sta !TMP3
    lda !TMP0 : sta !BUF_B_MINTX
    lda !TMP1 : sta !BUF_B_MAXTX

.cd_union:
    ; dma_min = min(cur_min, old_min)
    lda !TMP0
    cmp !TMP2
    bcc .cd_min_ok
    lda !TMP2
.cd_min_ok:
    sta !DMA_MINTX

    ; dma_max = signed max(cur_max, old_max) -> A
    lda !TMP1
    bpl .cd_cur_pos
    lda !TMP3                ; cur is empty (-1) -> take old_max
    bra .cd_have_max
.cd_cur_pos:
    lda !TMP3
    bmi .cd_take_cur         ; old is empty (-1) -> take cur_max
    lda !TMP1
    cmp !TMP3
    bcs .cd_have_max
    lda !TMP3
    bra .cd_have_max
.cd_take_cur:
    lda !TMP1
.cd_have_max:
    bmi .cd_empty
    sec
    sbc !DMA_MINTX
    bmi .cd_empty
    inc a
    sta !DMA_NCOLS
    rts
.cd_empty:
    stz !DMA_MINTX
    stz !DMA_NCOLS
    rts

; ============================================================================
; DmaDirtyCols: DMA A columns (1..10) starting at column X into VRAM buffer !TMP0
; ============================================================================
DmaDirtyCols:
    rep #$20
    xba : asl a : asl a      ; A = n_cols * 1024 bytes ($0400..$2800)
    sta $4305
    txa
    xba : asl a              ; A = start_col * 512 VRAM words ($0000..$2600)
    clc : adc !TMP0
    sta $2116
    txa
    xba : asl a : asl a      ; A = start_col * 1024 SRAM bytes
    clc : adc #$0400
    sta $4302
    lda #$1801
    sta $4300
    sep #$20
    lda #$80 : sta $2115
    lda #$70 : sta $4304
    lda #$01 : sta $420B
    rts

; ============================================================================
; DmaFramebufferAndSwap: Adaptive 1-VBlank (<=10 cols) or 2-VBlank (>10 cols)
; V-IRQ blanked dirty-column DMA + instant double-buffer flip!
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

    ; Fast path: <= 10 dirty tile cols (<= 10,240B) fits in ONE SINGLE VBlank!!
    lda !DMA_NCOLS
    cmp.w #11
    bcs .two_chunks

    jsr WaitLine208Blank
    rep #$20
    lda !DMA_NCOLS
    beq .do_flip_and_hud
    ldx !DMA_MINTX
    jsr DmaDirtyCols
    bra .do_flip_and_hud

.two_chunks:
    ; Split 11..20 dirty cols evenly into 2 chunks (each <= 10 cols <= 10,240B)
    lsr a
    sta !DMA_C1              ; Chunk 1 = DMA_NCOLS >> 1 (5..10 cols)

    ; ---- Chunk 1 ----
    jsr WaitLine208Blank
    rep #$20
    lda !DMA_C1
    ldx !DMA_MINTX
    jsr DmaDirtyCols
    ; Load HUD CGRAM 4..15 while still blanked (~scanline 8) so Header renders in full 16 colors!
    ldx #HudHdmaPal
    jsr DmaCgram12ForcedBlank
    sep #$20
    lda #$0F
    sta $2100

    ; During Chunk-1 active frame: restore Scene CGRAM 4..15 across scanlines 35..46,
    ; then reload HUD CGRAM 4..15 across scanlines 177..188!
    rep #$20
    lda.w #34
    jsr WaitScanlineIrq
    ldx.w #!SCENE_PAL12
    jsr HBlankLoadCgram12
    rep #$20
    lda.w #176
    jsr WaitScanlineIrq
    ldx #HudHdmaPal
    jsr HBlankLoadCgram12

    ; ---- Chunk 2: remaining (DMA_NCOLS - DMA_C1) cols + Swap + HUD ----
    jsr WaitLine208Blank
    rep #$20
    lda !DMA_MINTX
    clc : adc !DMA_C1
    tax                      ; start_col2 = DMA_MINTX + DMA_C1
    lda !DMA_NCOLS
    sec : sbc !DMA_C1        ; n_cols2 = DMA_NCOLS - DMA_C1 (6..10 cols)
    jsr DmaDirtyCols

.do_flip_and_hud:
    ; Flip display buffer, sync VFX telemetry & atomic MORPH palette swap while still blanked!
    sep #$20
    lda !VR_BUF_IDX
    bne .show_buf_b
    lda #$60
    bra .set_bg12
.show_buf_b:
    lda #$63
.set_bg12:
    sta $210B
    rep #$20
    lda !VFX_MODE
    sta !TEL_VFX_MODE
    lda !VFX_PHASE
    sta !TEL_VFX_PH
    lda !WANT_PAL_SC
    cmp !CUR_PAL_SC
    beq .no_palswap
    sta !CUR_PAL_SC
    bit #$0004
    bne .use_pal_morph
    lda !CUR_PALOFF
    sta !ACT_PALOFF
    lda !CUR_PALBANK
    sta !ACT_PALBANK
    bra .do_palswap
.use_pal_morph:
    and #$0003
    xba                      ; scene_idx * 256
    asl a                    ; scene_idx * 512
    clc : adc #$6000         ; $41:6000 + scene_idx * 512 = PAL_MORPH[scene_idx]
    sta !ACT_PALOFF
    lda #$0041               ; Bank $41
    sta !ACT_PALBANK
.do_palswap:
    ; DMA 512 bytes of active palette -> CGRAM $00 & rebuild WRAM HDMA restore tables!
    sep #$20
    stz $2121
    rep #$20
    lda #$2200
    sta $4300
    lda !ACT_PALOFF
    sta $4302
    lda #512
    sta $4305
    sep #$20
    lda !ACT_PALBANK
    sta $4304
    lda #$01
    sta $420B
    jsr BuildHdmaPalTables
.no_palswap:
    jsr DmaHudStatsRow
    sep #$20
    lda #$1E                 ; Re-arm WRAM CGRAM HDMA for next VBlank!
    sta !HDMA_EN
    lda #$0F
    sta $2100
    rts

; Wait for exact V-IRQ scanline A (16-bit), returns with IRQ disabled & sei
WaitScanlineIrq:
    rep #$20
    stz !IRQ_FLAG
    sta $4209
    sep #$20
    lda $4211
    lda #$A1                 ; NMI + V-IRQ + Auto-Joy
    sta $4200
    cli
.ws_irq:
    wai
    rep #$20
    lda !IRQ_FLAG
    beq .ws_irq
    sep #$20
    lda #$81                 ; Disable V-IRQ
    sta $4200
    sei
    rts

WaitLine208Blank:
    rep #$20
    lda.w #208
    jsr WaitScanlineIrq
    sep #$20
    stz !HDMA_EN             ; Pause HDMA cleanly during 10KB Channel-0 DMA!
    stz $420C
    lda #$80                 ; Forced blank ON at scanline 208
    sta $2100
    ; Always restore Scene CGRAM 4..15 immediately while blanked so CGRAM is never left in HUD state!
    ldx.w #!SCENE_PAL12
    jsr DmaCgram12ForcedBlank
    rts

; Fast 24-byte DMA of CGRAM 4..15 from Bank $00:X during Forced Blank
DmaCgram12ForcedBlank:
    sep #$20
    lda #$04
    sta $2121
    rep #$20
    lda #$2200
    sta $4300
    stx $4302
    lda.w #24
    sta $4305
    sep #$20
    lda #$00
    sta $4304
    lda #$01
    sta $420B
    rts

; Write 12 CGRAM colors (4..15) from Bank $00:X across 12 H-Blanks (1 color/H-Blank!).
; Uses BIT $4212 (V flag = H-Blank) with preloaded A/X/Y -> only 12 cycles (~72 mc) inside H-Blank!
HBlankLoadCgram12:
    rep #$30
    stx !TMP1                ; source pointer in Bank $00
    lda #$0004
    sta !TMP3                ; CGRAM index (4..15)
.hb_lp:
    ldx !TMP1                ; 16-bit X = full Bank $00 source address
    sep #$20                 ; 8-bit A, keep 16-bit X!
    lda $0001,x              ; preload color high byte
    pha
    lda $0000,x              ; preload color low byte
    pha
    sep #$10                 ; now 8-bit X/Y for zero-overhead H-Blank burst!
    plx                      ; X = color low byte
    ply                      ; Y = color high byte
    lda !TMP3                ; A = CGRAM index
.hb_wait_act:
    bit $4212
    bvs .hb_wait_act         ; wait until outside H-Blank
.hb_wait_hb:
    bit $4212
    bvc .hb_wait_hb          ; wait for start of fresh H-Blank!
    sta $2121                ; 4 cycles: CGADD
    stx $2122                ; 4 cycles: CGDATA lo
    sty $2122                ; 4 cycles: CGDATA hi (total ~72 mc << 248 mc H-Blank!)
    rep #$30
    inc !TMP1 : inc !TMP1
    inc !TMP3
    lda !TMP3
    cmp #$0010
    bcc .hb_lp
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
    beq .chk_y
    lda !RENDER_MODE
    eor #$0001
    sta !RENDER_MODE
.chk_y:
    ; Y ($4000): cycle real-time SuperFX 3DGS VFX mode (0..6 -> 0)!
    lda !JOY_NEW
    and #$4000
    beq .chk_select
    lda !VFX_MODE
    inc a
    cmp #$0007
    bcc .set_vfx
    lda #$0000
.set_vfx:
    sta !VFX_MODE
    stz !VFX_PHASE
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
    lda !VFX_MODE
    cmp #$0006
    bne .sel_load
    stz !VFX_PHASE           ; restart morph cleanly from newly selected scene!
.sel_load:
    jsr WaitVBlank
    jsr LoadActiveScene
.joy_done:
    rts

; ============================================================================
; InitHdmaRegs: Configure HDMA Channels 1..4 to stream CGRAM 4..15 from WRAM!
; ============================================================================
InitHdmaRegs:
    sep #$20
    lda #$03                 ; Mode 3: 2B -> $2121 (CGADD), 2B -> $2122 (CGDATA)
    sta $4310 : sta $4320 : sta $4330 : sta $4340
    lda #$21                 ; $2121 = CGADD
    sta $4311 : sta $4321 : sta $4331 : sta $4341
    lda #$7E                 ; WRAM bank $7E (safe during SuperFX RON=1!)
    sta $4314 : sta $4324 : sta $4334 : sta $4344
    rep #$20
    lda.w #!HDMA_CH1 : sta $4312
    lda.w #!HDMA_CH2 : sta $4322
    lda.w #!HDMA_CH3 : sta $4332
    lda.w #!HDMA_CH4 : sta $4342
    rts

; ============================================================================
; BuildHdmaPalTables: Build 4 WRAM HDMA tables ($7E:0400..$04FF) swapping
; CGRAM 4..15 to rich 16-color HUD palette on Header (y=3..42) & Footer
; (y=179..223) while keeping exact scene CGRAM 0..255 on Viewport (y=45..176)!
; ============================================================================
BuildHdmaPalTables:
    ; Copy 24 bytes of active palette's CGRAM 4..15 -> WRAM !SCENE_PAL12
    rep #$20
    lda !ACT_PALOFF
    clc : adc #$0008
    sta !TMP2
    sep #$20
    lda !ACT_PALBANK
    sta !TMP2+2
    ldy #$0000
.cp_scpal:
    lda [!TMP2],y
    sta !SCENE_PAL12,y
    iny
    cpy.w #24
    bne .cp_scpal

    ; Build Channels 1..4 (k=0..3, CGRAM base c=4+k*3, pal byte offset x=k*6)
    rep #$30
    ldx #$0000               ; pal byte offset (0, 6, 12, 18)
    ldy.w #!HDMA_CH1         ; WRAM table dest ($0400, $0440, $0480, $04C0)
    lda #$0004               ; CGRAM base index (4, 7, 10, 13)
    sta !TMP0
.ch_lp:
    phy                      ; save channel base addr

    ; Top Header Zone: load HUD c+0 (1 line), c+1 (1 line), c+2 (40 lines)
    sep #$20
    lda #1  : sta $0000,y : lda !TMP0 : sta $0001,y : sta $0002,y
    lda HudHdmaPal+0,x : sta $0003,y : lda HudHdmaPal+1,x : sta $0004,y
    lda #1  : sta $0005,y : lda !TMP0 : inc a : sta $0006,y : sta $0007,y
    lda HudHdmaPal+2,x : sta $0008,y : lda HudHdmaPal+3,x : sta $0009,y
    lda #40 : sta $000A,y : lda !TMP0 : inc a : inc a : sta $000B,y : sta $000C,y
    lda HudHdmaPal+4,x : sta $000D,y : lda HudHdmaPal+5,x : sta $000E,y

    ; Viewport Zone (y=45..176): restore exact scene c+0 (1), c+1 (1), c+2 (127 + 5)
    lda #1  : sta $000F,y : lda !TMP0 : sta $0010,y : sta $0011,y
    lda !SCENE_PAL12+0,x : sta $0012,y : lda !SCENE_PAL12+1,x : sta $0013,y
    lda #1  : sta $0014,y : lda !TMP0 : inc a : sta $0015,y : sta $0016,y
    lda !SCENE_PAL12+2,x : sta $0017,y : lda !SCENE_PAL12+3,x : sta $0018,y
    lda #127 : sta $0019,y : lda !TMP0 : inc a : inc a : sta $001A,y : sta $001B,y
    lda !SCENE_PAL12+4,x : sta $001C,y : lda !SCENE_PAL12+5,x : sta $001D,y
    lda #5  : sta $001E,y : lda !TMP0 : inc a : inc a : sta $001F,y : sta $0020,y
    lda !SCENE_PAL12+4,x : sta $0021,y : lda !SCENE_PAL12+5,x : sta $0022,y

    ; Bottom Footer Zone (y=179..223): load HUD c+0 (1), c+1 (1), c+2 (1) + terminator
    lda #1  : sta $0023,y : lda !TMP0 : sta $0024,y : sta $0025,y
    lda HudHdmaPal+0,x : sta $0026,y : lda HudHdmaPal+1,x : sta $0027,y
    lda #1  : sta $0028,y : lda !TMP0 : inc a : sta $0029,y : sta $002A,y
    lda HudHdmaPal+2,x : sta $002B,y : lda HudHdmaPal+3,x : sta $002C,y
    lda #1  : sta $002D,y : lda !TMP0 : inc a : inc a : sta $002E,y : sta $002F,y
    lda HudHdmaPal+4,x : sta $0030,y : lda HudHdmaPal+5,x : sta $0031,y
    lda #0  : sta $0032,y    ; HDMA table terminator!

    rep #$20
    ply
    tya : clc : adc #$0040 : tay
    txa : clc : adc #$0006 : tax
    lda !TMP0 : clc : adc #$0003 : sta !TMP0
    cmp #$0010
    bcs .ch_done
    jmp .ch_lp
.ch_done:
    rts

; ============================================================================
; LoadActiveScene: Read specimen from $42:(16 + scene*32), upload CGRAM palette,
; rebuild WRAM HDMA tables, and draw Row 3 specimen header on dark slate panel!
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
    sta !ACT_PALOFF
    lda $420016,x
    clc : adc #$0042
    sta !CUR_PALBANK
    sta !ACT_PALBANK
    lda $420018,x
    sta !CUR_SPLOFF
    lda $42001A,x
    clc : adc #$0042
    sta !CUR_SPLBANK

    ; Preload next scene metadata for Mode 6 (MORPH): next = (scene + 1) % NUM_SCENES
    lda !TEL_SCENE
    sta !CUR_PAL_SC
    sta !WANT_PAL_SC
    inc a
    cmp !NUM_SCENES
    bcc .nxt_ok
    lda #$0000
.nxt_ok:
    sta !NEXT_SCENE
    asl : asl : asl : asl : asl
    clc : adc.w #16
    tax
    lda $420010,x
    sta !NEXT_NSPLATS
    lda $420014,x
    sta !NEXT_PALOFF
    lda $420016,x
    clc : adc #$0042
    sta !NEXT_PALBANK
    lda $420018,x
    sta !NEXT_SPLOFF
    lda $42001A,x
    clc : adc #$0042
    sta !NEXT_SPLBANK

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

    ; Rebuild WRAM HDMA tables with this scene's exact CGRAM 4..15 restore values!
    jsr BuildHdmaPalTables

    ; Clear 32-tile staging buffer !HUD_ROW_BUF to solid dark slate panel ($2040)
    ; with beveled left/right panel caps on cols 0 and 31!
    rep #$30
    ldx #$0000
.clr_trow:
    lda #$2040               ; Tile 64 = solid dark slate panel fill (color 4)
    sta !HUD_ROW_BUF,x
    inx : inx
    cpx.w #64
    bne .clr_trow
    lda #$20D6               ; Tile 214: panel left beveled cap
    sta !HUD_ROW_BUF+0
    lda #$20D7               ; Tile 215: panel right beveled cap
    sta !HUD_ROW_BUF+62

    ; Cols 1..3: Specimen number "01:" / "02:" in gold ($2040)
    lda.w #('0'-$20)|$2040
    sta !HUD_ROW_BUF+2
    lda !TEL_SCENE
    inc a
    clc : adc.w #('0'-$20)
    ora #$2040
    sta !HUD_ROW_BUF+4
    lda.w #(':'-$20)|$2080   ; subtle silver colon
    sta !HUD_ROW_BUF+6

    ; Cols 5..20: Specimen ASCII name (16 bytes at $42:(16 + scene*32)) in pure white ($2000)
    ; (Spaces map to $2040 solid panel fill so they never punch holes!)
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
    beq .name_sp
    sec : sbc #$20
    rep #$20
    and #$003F
    ora #$2000
    bra .name_st
.name_sp:
    rep #$20
    lda #$2040
.name_st:
    sta !HUD_ROW_BUF,y
    inx
    iny : iny
    dec !TMP0
    bne .name_lp
.name_done:

    ; Col 21: Engraved vertical panel divider
    rep #$20
    lda #$20DB               ; Tile 219: engraved divider
    sta !HUD_ROW_BUF+42      ; col 21

    ; Cols 23..30: 4-digit splat count (white) + " SPL" (ice-silver)
    lda !CUR_NSPLATS
    ldy.w #46                ; col 23 = byte offset 46
    jsr WriteDec4
    lda.w #('S'-$20)|$2080
    sta !HUD_ROW_BUF+56      ; col 28
    lda.w #('P'-$20)|$2080
    sta !HUD_ROW_BUF+58      ; col 29
    lda.w #('L'-$20)|$2080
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
; DrawStaticHud: Sleek 1993 Argonaut/Nintendo SuperFX Retail Console UI
;   - Row 1..4 : Recessed dark-slate Header Panel with SuperFX emblem & 1993 pill
;   - Row 5..22: Heavy beveled metallic CRT viewport frame + minimal side trim
;   - Row 23..26: Recessed dark-slate Footer Command Dock with colored SNES icons
; ============================================================================
DrawStaticHud:
    sep #$20
    lda #$80
    sta $2115
    rep #$20

    ; ---- Header Panel Top Bevel (Row 1: $7420..$743F) ----
    lda #$7420
    jsr DrawPanelTopBevel

    ; ---- Header Row 2 ($7440..$745F): [FX] SUPER FX2 <> 2026 RELICS  [1993] ----
    lda #$7440
    sta $2116
    lda #$20D6               ; col 0: panel left cap
    sta $2118
    lda #$20E7               ; col 1: SuperFX emblem left
    sta $2118
    lda #$20E8               ; col 2: SuperFX emblem right
    sta $2118
    lda #$2040               ; col 3: panel fill
    sta $2118
    ldx #HudBrandA : jsr StreamStrGold   ; cols 4..12: "SUPER FX2" (9)
    lda #$20DC               ; col 13: gold diamond separator
    sta $2118
    ldx #HudBrandB : jsr StreamStrGold   ; cols 14..24: "2026 RELICS" (11)
    lda #$2040               ; col 25: panel fill
    sta $2118
    lda #$20F3               ; cols 26..29: [1993] recessed hardware pill
    sta $2118
    lda #$20F4
    sta $2118
    lda #$20F5
    sta $2118
    lda #$20F6
    sta $2118
    lda #$2040               ; col 30: panel fill
    sta $2118
    lda #$20D7               ; col 31: panel right cap
    sta $2118

    ; ---- Header Panel Bottom Bevel (Row 4: $7480..$749F) ----
    lda #$7480
    jsr DrawPanelBotBevel

    ; ---- CRT Viewport Top Bevel Frame (Row 5, cols 5..26: $74A5) ----
    lda #$74A5
    sta $2116
    lda #$20C4               ; col 5: top-left riveted gold/steel corner
    sta $2118
    ldx.w #9
    lda #$20C0               ; cols 6..14: top metallic bevel rail
.top_l:
    sta $2118 : dex : bne .top_l
    lda #$20C8               ; col 15: top center hardware notch left
    sta $2118
    lda #$20C9               ; col 16: top center hardware notch right
    sta $2118
    ldx.w #9
    lda #$20C0               ; cols 17..25: top metallic bevel rail
.top_r:
    sta $2118 : dex : bne .top_r
    lda #$20C5               ; col 26: top-right riveted gold/steel corner
    sta $2118

    ; ---- CRT Viewport Bottom Bevel Frame (Row 22, cols 5..26: $76C5) ----
    lda #$76C5
    sta $2116
    lda #$20C6               ; col 5: bottom-left riveted corner
    sta $2118
    ldx.w #9
    lda #$20C1               ; cols 6..14: bottom metallic bevel rail
.bot_l:
    sta $2118 : dex : bne .bot_l
    lda #$20CA               ; col 15: bottom center hardware notch left
    sta $2118
    lda #$20CB               ; col 16: bottom center hardware notch right
    sta $2118
    ldx.w #9
    lda #$20C1               ; cols 17..25: bottom metallic bevel rail
.bot_r:
    sta $2118 : dex : bne .bot_r
    lda #$20C7               ; col 26: bottom-right riveted corner
    sta $2118

    ; ---- CRT Viewport Left & Right Bevel Rails (Rows 6..21, cols 5 and 26) ----
    ldy.w #6
.side_lp:
    tya
    asl : asl : asl : asl : asl
    clc : adc #$7405         ; col 5
    sta $2116
    lda #$20C2               ; tile 194: left beveled rail
    sta $2118
    tya
    asl : asl : asl : asl : asl
    clc : adc #$741A         ; col 26
    sta $2116
    lda #$20C3               ; tile 195: right beveled rail
    sta $2118
    iny
    cpy.w #22
    bne .side_lp

    ; ---- Clean Minimal Left Hardware Trim Rail (col 2, rows 9..18) ----
    lda #$7522 : sta $2116 : lda #$20CC : sta $2118 ; row 9: top cap
    ldy.w #10
.ltrim_lp:
    tya : asl : asl : asl : asl : asl : clc : adc #$7402 : sta $2116
    lda #$20CD               ; sleek vertical steel rib (zero clutter!)
    sta $2118
    iny : cpy.w #18 : bne .ltrim_lp
    lda #$7642 : sta $2116 : lda #$20CF : sta $2118 ; row 18: bottom cap

    ; ---- Clean Minimal Right Hardware Trim Caps (col 29, rows 9 & 18; rows 10..17 = live zoom meter!) ----
    lda #$753D : sta $2116 : lda #$20CC : sta $2118 ; row 9: top cap
    lda #$765D : sta $2116 : lda #$20CF : sta $2118 ; row 18: bottom cap

    ; ---- Footer Command Dock Top Bevel (Row 23: $76E0..$76FF) ----
    lda #$76E0
    jsr DrawPanelTopBevel

    ; ---- Footer Row 25 ($7720..$773F): Iconified Colored SNES Button Controls ----
    ; Cols 1..30: [D-PAD]ORB [L][R]ZM [Y]FX [X]PTS [SEL]NEXT [B]RST
    lda #$7720
    sta $2116
    lda #$20D6               ; col 0: panel left cap
    sta $2118
    lda #$20DD               ; col 1: [D-PAD] cross icon
    sta $2118
    ldx #HudCtrlOrb  : jsr StreamStrSilver ; cols 2..5: "ORB "
    lda #$20E1               ; col 6: [L] lavender shoulder cap
    sta $2118
    lda #$20E2               ; col 7: [R] lavender shoulder cap
    sta $2118
    ldx #HudCtrlZm   : jsr StreamStrSilver ; cols 8..10: "ZM "
    lda #$20F7               ; col 11: [Y] SuperFX gold circle button!
    sta $2118
    ldx #HudCtrlFx   : jsr StreamStrGold   ; cols 12..14: "FX " (gold highlight!)
    lda #$20E0               ; col 15: [X] sky-blue circle button
    sta $2118
    ldx #HudCtrlPts  : jsr StreamStrSilver ; cols 16..19: "PTS "
    lda #$20E3               ; col 20: [SEL left]
    sta $2118
    lda #$20E4               ; col 21: [SEL right]
    sta $2118
    ldx #HudCtrlNext : jsr StreamStrSilver ; cols 22..26: "NEXT "
    lda #$20DF               ; col 27: [B] coral-red circle button
    sta $2118
    ldx #HudCtrlRst  : jsr StreamStrSilver ; cols 28..30: "RST"
    lda #$20D7               ; col 31: panel right cap
    sta $2118

    ; ---- Footer Command Dock Bottom Bevel (Row 26: $7740..$775F) ----
    lda #$7740
    jsr DrawPanelBotBevel
    rts

DrawPanelTopBevel:
    sta $2116
    lda #$20D4               ; col 0: top-left corner cap
    sta $2118
    ldx.w #30
    lda #$20D3               ; cols 1..30: metallic top highlight bevel
.ptb_lp:
    sta $2118 : dex : bne .ptb_lp
    lda #$20D5               ; col 31: top-right corner cap
    sta $2118
    rts

DrawPanelBotBevel:
    sta $2116
    lda #$20D9               ; col 0: bottom-left corner cap
    sta $2118
    ldx.w #30
    lda #$20D8               ; cols 1..30: metallic bottom bevel + shadow
.pbb_lp:
    sta $2118 : dex : bne .pbb_lp
    lda #$20DA               ; col 31: bottom-right corner cap
    sta $2118
    rts

; Stream null-terminated string at X directly to $2118 (current VRAM addr)
StreamStrGold:
    lda #$2040
    bra StreamStrCommon
StreamStrSilver:
    lda #$2080
StreamStrCommon:
    sta !TMP0
.ss_lp:
    sep #$20
    lda $0000,x
    beq .ss_done
    sec : sbc #$20
    rep #$20
    and #$003F
    ora !TMP0
    sta $2118
    inx
    bra .ss_lp
.ss_done:
    rep #$20
    rts

; ============================================================================
; BuildHudStatsRow & DmaHudStatsRow: Row 24 live telemetry on dark slate panel!
;   [LED]06FPS|Y000 P+00|FX:LIGHT [GAUS] / [PTS]
; ============================================================================
BuildHudStatsRow:
    rep #$30
    ldx #$0000
.clr_srow:
    lda #$2040               ; solid dark slate panel fill (color 4)
    sta !HUD_ROW_BUF,x
    inx : inx
    cpx.w #64
    bne .clr_srow
    lda #$20D6               ; col 0: panel left cap
    sta !HUD_ROW_BUF+0
    lda #$20D7               ; col 31: panel right cap
    sta !HUD_ROW_BUF+62

    ; Col 1: Live status LED (emerald in GAUS, sky-blue in PTS!)
    lda !RENDER_MODE
    bne .led_pts
    lda #$20E9               ; Tile 233: emerald glow LED
    bra .led_st
.led_pts:
    lda #$20EA               ; Tile 234: sky-blue glow LED
.led_st:
    sta !HUD_ROW_BUF+2       ; col 1

    ; Cols 2..3: FPS (2 digits, pure white), Cols 4..6: "FPS" (ice-silver)
    lda !TEL_FPS
    ldy.w #4                 ; col 2
    jsr WriteDec2
    lda.w #('F'-$20)|$2080 : sta !HUD_ROW_BUF+8   ; col 4
    lda.w #('P'-$20)|$2080 : sta !HUD_ROW_BUF+10  ; col 5
    lda.w #('S'-$20)|$2080 : sta !HUD_ROW_BUF+12  ; col 6

    ; Col 7: Engraved vertical divider
    lda #$20DB               ; Tile 219
    sta !HUD_ROW_BUF+14      ; col 7

    ; Col 8: "Y" (silver) + Cols 9..11: YAW (3 digits, white)
    lda.w #('Y'-$20)|$2080 : sta !HUD_ROW_BUF+16  ; col 8
    lda !TEL_YAW
    ldy.w #18                ; col 9
    jsr WriteDec3

    ; Col 13: "P" (silver) + Cols 14..16: PITCH (+/-00, white)
    lda.w #('P'-$20)|$2080 : sta !HUD_ROW_BUF+26  ; col 13
    lda !TEL_PITCH
    bpl .p_pos
    eor #$FFFF : inc a
    pha
    lda.w #('-'-$20)|$2000
    sta !HUD_ROW_BUF+28      ; col 14
    pla
    bra .p_num
.p_pos:
    pha
    lda.w #('+'-$20)|$2000
    sta !HUD_ROW_BUF+28      ; col 14
    pla
.p_num:
    ldy.w #30                ; col 15
    jsr WriteDec2

    ; Col 17: Engraved vertical divider
    lda #$20DB
    sta !HUD_ROW_BUF+34      ; col 17

    ; Cols 18..25: "FX:" + 5-char active VFX badge (silver when OFF, gold when active!)
    lda !VFX_MODE
    beq .fx_lbl_off
    lda.w #('F'-$20)|$2000 : sta !HUD_ROW_BUF+36  ; col 18 (white when active)
    lda.w #('X'-$20)|$2000 : sta !HUD_ROW_BUF+38  ; col 19
    lda.w #(':'-$20)|$2080 : sta !HUD_ROW_BUF+40  ; col 20
    lda #$2040                                     ; gold bank for active VFX name!
    bra .fx_lbl_go
.fx_lbl_off:
    lda.w #('F'-$20)|$2080 : sta !HUD_ROW_BUF+36  ; col 18 (silver when OFF)
    lda.w #('X'-$20)|$2080 : sta !HUD_ROW_BUF+38  ; col 19
    lda.w #(':'-$20)|$2080 : sta !HUD_ROW_BUF+40  ; col 20
    lda #$2080                                     ; silver bank for "OFF  "
.fx_lbl_go:
    sta !TMP0
    ; x = VFX_MODE * 5 -> VfxBadgeTable + x
    lda !VFX_MODE
    asl : asl
    clc : adc !VFX_MODE
    tax
    ldy.w #42                ; col 21 = byte offset 42
    lda #$0005
    sta !TMP1
.fx_ch_lp:
    sep #$20
    lda VfxBadgeTable,x
    cmp #$20
    beq .fx_ch_sp
    sec : sbc #$20
    rep #$20
    and #$003F
    ora !TMP0
    bra .fx_ch_st
.fx_ch_sp:
    rep #$20
    lda #$2040               ; solid dark slate panel fill
.fx_ch_st:
    sta !HUD_ROW_BUF,y
    inx
    iny : iny
    dec !TMP1
    bne .fx_ch_lp

    ; Compute right-rail zoom pip row (0..7) from CUR_CAMDIST (12288..26624)
    lda !CUR_CAMDIST
    sec : sbc #12288
    bpl .zp_ok
    lda #$0000
.zp_ok:
    lsr : lsr : lsr : lsr : lsr : lsr : lsr : lsr : lsr : lsr : lsr ; / 2048 -> 0..7
    cmp #$0008
    bcc .zp_st
    lda #$0007
.zp_st:
    sta !ZOOM_PIP

    ; Cols 27..30: 4-Tile Illuminated Hardware Mode Pill ([GAUS] emerald vs [PTS] sky-blue!)
    lda !RENDER_MODE
    bne .mode_pts
    lda #$20EB : sta !HUD_ROW_BUF+54 ; col 27
    lda #$20EC : sta !HUD_ROW_BUF+56 ; col 28
    lda #$20ED : sta !HUD_ROW_BUF+58 ; col 29
    lda #$20EE : sta !HUD_ROW_BUF+60 ; col 30
    rts
.mode_pts:
    lda #$20EF : sta !HUD_ROW_BUF+54 ; col 27
    lda #$20F0 : sta !HUD_ROW_BUF+56 ; col 28
    lda #$20F1 : sta !HUD_ROW_BUF+58 ; col 29
    lda #$20F2 : sta !HUD_ROW_BUF+60 ; col 30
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

    ; Update 8-segment live right-rail zoom meter (col 29, rows 10..17, 8 words!)
    rep #$20
    ldx #$0000
    lda #$755D               ; row 10, col 29 ($7400 + 10*32 + 29)
    sta !TMP0
.zm_lp:
    lda !TMP0
    sta $2116
    cpx !ZOOM_PIP
    beq .zm_act
    lda #$20D0               ; dim steel tick
    bra .zm_wr
.zm_act:
    lda #$20D1               ; bright gold active zoom pip!
.zm_wr:
    sta $2118
    lda !TMP0
    clc : adc #$0020         ; next tile row (+32 words)
    sta !TMP0
    inx
    cpx #$0008
    bne .zm_lp
    rts

; ---- Constant Strings & 12-Color HDMA HUD Palette (CGRAM 4..15) ----
ZeroWord:
    dw $0000
HudHdmaPal:
    dw $1C83                 ;  4: Dark Slate Panel Surface (24, 32, 56)
    dw $0C21                 ;  5: Deep Shadow / Recessed Well (8, 8, 24)
    dw $2CE6                 ;  6: Brushed Gunmetal Mid-Dark (48, 56, 88)
    dw $6AB2                 ;  7: Silver-Blue Bevel Highlight (144, 168, 208)
    dw $4365                 ;  8: Emerald Green (A button, LED, GAUS)
    dw $25C2                 ;  9: Deep Emerald Shadow
    dw $7EE7                 ; 10: Sky-Blue Cyan (X button, FX emblem, PTS)
    dw $5563                 ; 11: Deep Cobalt Shadow
    dw $2D5E                 ; 12: Coral-Red (B button)
    dw $75D2                 ; 13: SNES Lavender-Purple (L/R, SEL/ST)
    dw $0DF6                 ; 14: Warm Copper / Gold Shadow
    dw $7337                 ; 15: Ice-Silver Secondary Text

HudBrandA:    db "SUPER FX2", 0
HudBrandB:    db "2026 RELICS", 0
HudCtrlOrb:   db "ORB ", 0
HudCtrlZm:    db "ZM ", 0
HudCtrlFx:    db "FX ", 0
HudCtrlPts:   db "PTS ", 0
HudCtrlNext:  db "NEXT ", 0
HudCtrlRst:   db "RST", 0
VfxBadgeTable:
    db "OFF  "
    db "LIGHT"
    db "TWIST"
    db "WOBBL"
    db "SHATR"
    db "SLICE"
    db "MORPH"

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
    lda !HDMA_EN             ; Sync WRAM CGRAM HDMA enable cleanly in VBlank!
    sta $420C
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

; Include 4bpp HUD font + 1993 SuperFX chrome & SNES button tiles (8192 bytes = 256 tiles)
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

; Bank $02:$B000 (File $13000 = GSU Linear Bank $41:$3000): Speed LUTs (THRESH + 3-Zone ROW_META/SOLID_W)
org $02B000
    incbin "../out/speed_luts.bin"

; ============================================================================
; Bank $04..$07 (File $20000..$3FFFF = GSU Linear Banks $42..$43): SPLATS.BIN
; (Patched cleanly at file offset $20000 by build.py with checksum recompute!)
; ============================================================================
org $07FFFF
    db $00
