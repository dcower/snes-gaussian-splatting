// Minimal headless libretro frontend for real SNES + SuperFX (bsnes / snes9x)
// Captures authentic SNES PPU frames, injects SNES joypad inputs, and inspects
// SNES WRAM counters for exact SuperFX frame-rate measurement.

#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Libretro API constants & types (from libretro.h)
#define RETRO_ENVIRONMENT_SET_PIXEL_FORMAT 10
#define RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY 9
#define RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY 31
#define RETRO_ENVIRONMENT_GET_CAN_DUPE 3
#define RETRO_ENVIRONMENT_GET_VARIABLE 15
#define RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE 17
#define RETRO_ENVIRONMENT_GET_LOG_INTERFACE 27

#define RETRO_PIXEL_FORMAT_0RGB1555 0
#define RETRO_PIXEL_FORMAT_XRGB8888 1
#define RETRO_PIXEL_FORMAT_RGB565 2

#define RETRO_DEVICE_JOYPAD 1
#define RETRO_DEVICE_ID_JOYPAD_B 0
#define RETRO_DEVICE_ID_JOYPAD_Y 1
#define RETRO_DEVICE_ID_JOYPAD_SELECT 2
#define RETRO_DEVICE_ID_JOYPAD_START 3
#define RETRO_DEVICE_ID_JOYPAD_UP 4
#define RETRO_DEVICE_ID_JOYPAD_DOWN 5
#define RETRO_DEVICE_ID_JOYPAD_LEFT 6
#define RETRO_DEVICE_ID_JOYPAD_RIGHT 7
#define RETRO_DEVICE_ID_JOYPAD_A 8
#define RETRO_DEVICE_ID_JOYPAD_X 9
#define RETRO_DEVICE_ID_JOYPAD_L 10
#define RETRO_DEVICE_ID_JOYPAD_R 11

#define RETRO_MEMORY_SAVE_RAM 0
#define RETRO_MEMORY_SYSTEM_RAM 2

struct retro_game_info {
    const char *path;
    const void *data;
    size_t size;
    const char *meta;
};

struct retro_system_av_info {
    struct {
        unsigned base_width;
        unsigned base_height;
        unsigned max_width;
        unsigned max_height;
        float aspect_ratio;
    } geometry;
    struct {
        double fps;
        double sample_rate;
    } timing;
};

typedef bool (*retro_environment_t)(unsigned cmd, void *data);
typedef void (*retro_video_refresh_t)(const void *data, unsigned width, unsigned height, size_t pitch);
typedef void (*retro_audio_sample_t)(int16_t left, int16_t right);
typedef size_t (*retro_audio_sample_batch_t)(const int16_t *data, size_t frames);
typedef void (*retro_input_poll_t)(void);
typedef int16_t (*retro_input_state_t)(unsigned port, unsigned device, unsigned index, unsigned id);

static unsigned g_pixel_format = RETRO_PIXEL_FORMAT_0RGB1555;
static uint8_t *g_rgb_frame = NULL;
static unsigned g_frame_w = 0, g_frame_h = 0;
static uint16_t g_joypad_mask = 0;

struct retro_variable {
    const char *key;
    const char *value;
};

static bool g_raw_color = false;

static bool cb_environment(unsigned cmd, void *data) {
    switch (cmd) {
        case RETRO_ENVIRONMENT_SET_PIXEL_FORMAT: {
            unsigned fmt = *(const unsigned *)data;
            if (fmt <= RETRO_PIXEL_FORMAT_RGB565) {
                g_pixel_format = fmt;
                return true;
            }
            return false;
        }
        case RETRO_ENVIRONMENT_GET_CAN_DUPE:
            *(bool *)data = true;
            return true;
        case RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY:
        case RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY:
            *(const char **)data = "/tmp";
            return true;
        case RETRO_ENVIRONMENT_GET_VARIABLE: {
            struct retro_variable *var = (struct retro_variable *)data;
            if (!var || !var->key) return false;
            if (g_raw_color) {
                if (strcmp(var->key, "bsnes_gamma") == 0) { var->value = "100"; return true; }
                if (strcmp(var->key, "bsnes_luminance") == 0) { var->value = "100"; return true; }
                if (strcmp(var->key, "bsnes_saturation") == 0) { var->value = "100"; return true; }
                if (strcmp(var->key, "bsnes_video_gamma") == 0) { var->value = "100"; return true; }
                if (strcmp(var->key, "bsnes_video_luminance") == 0) { var->value = "100"; return true; }
                if (strcmp(var->key, "bsnes_video_saturation") == 0) { var->value = "100"; return true; }
                if (strcmp(var->key, "bsnes_gamma_ramp") == 0) { var->value = "OFF"; return true; }
            }
            return false;
        }
        case RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE:
            *(bool *)data = false;
            return true;
        default:
            return false;
    }
}

static void cb_video_refresh(const void *data, unsigned width, unsigned height, size_t pitch) {
    if (!data || width == 0 || height == 0) return;
    if (width != g_frame_w || height != g_frame_h) {
        g_frame_w = width;
        g_frame_h = height;
        free(g_rgb_frame);
        g_rgb_frame = (uint8_t *)malloc((size_t)width * height * 3);
    }
    const uint8_t *src = (const uint8_t *)data;
    for (unsigned y = 0; y < height; y++) {
        uint8_t *dst_row = g_rgb_frame + (size_t)y * width * 3;
        if (g_pixel_format == RETRO_PIXEL_FORMAT_XRGB8888) {
            const uint32_t *row = (const uint32_t *)(src + y * pitch);
            for (unsigned x = 0; x < width; x++) {
                uint32_t p = row[x];
                dst_row[x * 3 + 0] = (p >> 16) & 0xFF;
                dst_row[x * 3 + 1] = (p >> 8) & 0xFF;
                dst_row[x * 3 + 2] = p & 0xFF;
            }
        } else if (g_pixel_format == RETRO_PIXEL_FORMAT_RGB565) {
            const uint16_t *row = (const uint16_t *)(src + y * pitch);
            for (unsigned x = 0; x < width; x++) {
                uint16_t p = row[x];
                uint8_t r = (p >> 11) & 0x1F;
                uint8_t g = (p >> 5) & 0x3F;
                uint8_t b = p & 0x1F;
                dst_row[x * 3 + 0] = (r << 3) | (r >> 2);
                dst_row[x * 3 + 1] = (g << 2) | (g >> 4);
                dst_row[x * 3 + 2] = (b << 3) | (b >> 2);
            }
        } else {
            const uint16_t *row = (const uint16_t *)(src + y * pitch);
            for (unsigned x = 0; x < width; x++) {
                uint16_t p = row[x];
                uint8_t r = (p >> 10) & 0x1F;
                uint8_t g = (p >> 5) & 0x1F;
                uint8_t b = p & 0x1F;
                dst_row[x * 3 + 0] = (r << 3) | (r >> 2);
                dst_row[x * 3 + 1] = (g << 3) | (g >> 2);
                dst_row[x * 3 + 2] = (b << 3) | (b >> 2);
            }
        }
    }
}

static void cb_audio_sample(int16_t left, int16_t right) { (void)left; (void)right; }
static size_t cb_audio_sample_batch(const int16_t *data, size_t frames) { (void)data; return frames; }
static void cb_input_poll(void) {}
static int16_t cb_input_state(unsigned port, unsigned device, unsigned index, unsigned id) {
    (void)index;
    if (port == 0 && device == RETRO_DEVICE_JOYPAD && id < 16) {
        return (g_joypad_mask & (1u << id)) ? 1 : 0;
    }
    return 0;
}

static void save_ppm(const char *path) {
    if (!g_rgb_frame || g_frame_w == 0 || g_frame_h == 0) return;
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", path);
        return;
    }
    fprintf(f, "P6\n%u %u\n255\n", g_frame_w, g_frame_h);
    fwrite(g_rgb_frame, 1, (size_t)g_frame_w * g_frame_h * 3, f);
    fclose(f);
}

static uint16_t parse_buttons(const char *s) {
    uint16_t mask = 0;
    if (!s) return 0;
    char buf[128];
    strncpy(buf, s, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = 0;
    for (char *tok = strtok(buf, ",+"); tok; tok = strtok(NULL, ",+")) {
        if (strcmp(tok, "B") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_B);
        else if (strcmp(tok, "Y") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_Y);
        else if (strcmp(tok, "SELECT") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_SELECT);
        else if (strcmp(tok, "START") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_START);
        else if (strcmp(tok, "UP") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_UP);
        else if (strcmp(tok, "DOWN") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_DOWN);
        else if (strcmp(tok, "LEFT") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_LEFT);
        else if (strcmp(tok, "RIGHT") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_RIGHT);
        else if (strcmp(tok, "A") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_A);
        else if (strcmp(tok, "X") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_X);
        else if (strcmp(tok, "L") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_L);
        else if (strcmp(tok, "R") == 0) mask |= (1u << RETRO_DEVICE_ID_JOYPAD_R);
    }
    return mask;
}

typedef struct {
    int start_frame;
    int end_frame;
    uint16_t mask;
} InputEvent;

typedef struct {
    int frame;
    char path[256];
} DumpEvent;

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <core.dylib> <rom.sfc> <num_frames> [--hold start:end:BTN] [--dump frame:out.ppm] [--dump-wram out.bin] [--dump-sram out.bin]\n", argv[0]);
        return 1;
    }
    const char *core_path = argv[1];
    const char *rom_path = argv[2];
    int num_frames = atoi(argv[3]);

    InputEvent inputs[256];
    int n_inputs = 0;
    DumpEvent dumps[256];
    int n_dumps = 0;
    const char *wram_dump = NULL;
    const char *sram_dump = NULL;

    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--hold") == 0 && i + 1 < argc && n_inputs < 256) {
            char buf[256];
            strncpy(buf, argv[++i], sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = 0;
            char *p1 = strchr(buf, ':');
            char *p2 = p1 ? strchr(p1 + 1, ':') : NULL;
            if (p1 && p2) {
                *p1 = 0; *p2 = 0;
                inputs[n_inputs].start_frame = atoi(buf);
                inputs[n_inputs].end_frame = atoi(p1 + 1);
                inputs[n_inputs].mask = parse_buttons(p2 + 1);
                n_inputs++;
            }
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc && n_dumps < 256) {
            char buf[300];
            strncpy(buf, argv[++i], sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = 0;
            char *p1 = strchr(buf, ':');
            if (p1) {
                *p1 = 0;
                dumps[n_dumps].frame = atoi(buf);
                strncpy(dumps[n_dumps].path, p1 + 1, sizeof(dumps[n_dumps].path) - 1);
                n_dumps++;
            }
        } else if (strcmp(argv[i], "--dump-wram") == 0 && i + 1 < argc) {
            wram_dump = argv[++i];
        } else if (strcmp(argv[i], "--dump-sram") == 0 && i + 1 < argc) {
            sram_dump = argv[++i];
        } else if (strcmp(argv[i], "--raw-color") == 0) {
            g_raw_color = true;
        }
    }

    void *lib = dlopen(core_path, RTLD_LAZY);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }

    void (*retro_init)(void) = dlsym(lib, "retro_init");
    void (*retro_deinit)(void) = dlsym(lib, "retro_deinit");
    void (*retro_set_environment)(retro_environment_t) = dlsym(lib, "retro_set_environment");
    void (*retro_set_video_refresh)(retro_video_refresh_t) = dlsym(lib, "retro_set_video_refresh");
    void (*retro_set_audio_sample)(retro_audio_sample_t) = dlsym(lib, "retro_set_audio_sample");
    void (*retro_set_audio_sample_batch)(retro_audio_sample_batch_t) = dlsym(lib, "retro_set_audio_sample_batch");
    void (*retro_set_input_poll)(retro_input_poll_t) = dlsym(lib, "retro_set_input_poll");
    void (*retro_set_input_state)(retro_input_state_t) = dlsym(lib, "retro_set_input_state");
    bool (*retro_load_game)(const struct retro_game_info *) = dlsym(lib, "retro_load_game");
    void (*retro_unload_game)(void) = dlsym(lib, "retro_unload_game");
    void (*retro_run)(void) = dlsym(lib, "retro_run");
    void (*retro_get_system_av_info)(struct retro_system_av_info *) = dlsym(lib, "retro_get_system_av_info");
    void *(*retro_get_memory_data)(unsigned) = dlsym(lib, "retro_get_memory_data");
    size_t (*retro_get_memory_size)(unsigned) = dlsym(lib, "retro_get_memory_size");

    retro_set_environment(cb_environment);
    retro_set_video_refresh(cb_video_refresh);
    retro_set_audio_sample(cb_audio_sample);
    retro_set_audio_sample_batch(cb_audio_sample_batch);
    retro_set_input_poll(cb_input_poll);
    retro_set_input_state(cb_input_state);
    retro_init();

    FILE *rf = fopen(rom_path, "rb");
    if (!rf) {
        fprintf(stderr, "Cannot open ROM: %s\n", rom_path);
        return 1;
    }
    fseek(rf, 0, SEEK_END);
    long rsize = ftell(rf);
    fseek(rf, 0, SEEK_SET);
    uint8_t *rdata = (uint8_t *)malloc((size_t)rsize);
    fread(rdata, 1, (size_t)rsize, rf);
    fclose(rf);

    struct retro_game_info ginfo = { rom_path, rdata, (size_t)rsize, NULL };
    if (!retro_load_game(&ginfo)) {
        fprintf(stderr, "retro_load_game failed!\n");
        return 1;
    }

    struct retro_system_av_info av;
    retro_get_system_av_info(&av);
    printf("Loaded %s (%ld bytes) | Core timing: %.4f Hz | Base: %ux%u\n",
           rom_path, rsize, av.timing.fps, av.geometry.base_width, av.geometry.base_height);

    for (int f = 0; f < num_frames; f++) {
        g_joypad_mask = 0;
        for (int j = 0; j < n_inputs; j++) {
            if (f >= inputs[j].start_frame && f <= inputs[j].end_frame) {
                g_joypad_mask |= inputs[j].mask;
            }
        }
        retro_run();
        for (int d = 0; d < n_dumps; d++) {
            if (dumps[d].frame == f) {
                save_ppm(dumps[d].path);
                printf("Saved frame %d (%ux%u) -> %s\n", f, g_frame_w, g_frame_h, dumps[d].path);
            }
        }
    }

    if (wram_dump && retro_get_memory_data && retro_get_memory_size) {
        void *p = retro_get_memory_data(RETRO_MEMORY_SYSTEM_RAM);
        size_t sz = retro_get_memory_size(RETRO_MEMORY_SYSTEM_RAM);
        if (p && sz > 0) {
            FILE *wf = fopen(wram_dump, "wb");
            if (wf) { fwrite(p, 1, sz, wf); fclose(wf); }
            printf("Dumped WRAM (%zu bytes) -> %s\n", sz, wram_dump);
        }
    }
    if (sram_dump && retro_get_memory_data && retro_get_memory_size) {
        void *p = retro_get_memory_data(RETRO_MEMORY_SAVE_RAM);
        size_t sz = retro_get_memory_size(RETRO_MEMORY_SAVE_RAM);
        if (p && sz > 0) {
            FILE *sf = fopen(sram_dump, "wb");
            if (sf) { fwrite(p, 1, sz, sf); fclose(sf); }
            printf("Dumped SRAM (%zu bytes) -> %s\n", sz, sram_dump);
        }
    }

    // Print WRAM telemetry block ($7E:0010..$7E:0041)
    if (retro_get_memory_data && retro_get_memory_size) {
        uint8_t *wram = (uint8_t *)retro_get_memory_data(RETRO_MEMORY_SYSTEM_RAM);
        size_t wsz = retro_get_memory_size(RETRO_MEMORY_SYSTEM_RAM);
        if (wram && wsz >= 66) {
            uint16_t vblanks = (uint16_t)(wram[0x10] | (wram[0x11] << 8));
            uint16_t gsu_frames = (uint16_t)(wram[0x12] | (wram[0x13] << 8));
            uint16_t last_vbl = (uint16_t)(wram[0x14] | (wram[0x15] << 8));
            uint16_t yaw = (uint16_t)(wram[0x16] | (wram[0x17] << 8));
            uint16_t pitch = (uint16_t)(wram[0x18] | (wram[0x19] << 8));
            uint16_t scene = (uint16_t)(wram[0x1A] | (wram[0x1B] << 8));
            uint16_t visible = (uint16_t)(wram[0x1C] | (wram[0x1D] << 8));
            uint16_t cam_dist = (uint16_t)(wram[0x2E] | (wram[0x2F] << 8));
            uint16_t auto_orb = (uint16_t)(wram[0x30] | (wram[0x31] << 8));
            uint16_t rmode = (uint16_t)(wram[0x34] | (wram[0x35] << 8));
            uint16_t vfx_mode = (uint16_t)(wram[0x3E] | (wram[0x3F] << 8));
            uint16_t vfx_phase = (uint16_t)(wram[0x40] | (wram[0x41] << 8));
            printf("WRAM telemetry: vblanks=%u gsu_frames=%u last_frame_vbl=%u yaw=%u pitch=%d scene=%u visible_splats=%u cam_dist=%u auto_orbit=%u render_mode=%u vfx_mode=%u vfx_phase=%u\n",
                   vblanks, gsu_frames, last_vbl, yaw, (int16_t)pitch, scene, visible, cam_dist, auto_orb, rmode, vfx_mode, vfx_phase);
            if (vblanks > 0 && gsu_frames > 0) {
                double fps = (double)gsu_frames * av.timing.fps / (double)vblanks;
                printf("Measured SuperFX FPS: %.2f FPS (%.2f VBlanks/frame)\n",
                       fps, (double)vblanks / (double)gsu_frames);
            }
        }
    }

    retro_unload_game();
    retro_deinit();
    free(rdata);
    free(g_rgb_frame);
    dlclose(lib);
    return 0;
}
