// localStorage-backed save channel for the wasm build (save.sx calls these
// only when OS == .wasm). Integer keys — no string marshalling needed.
// On every other target these compile as inert stubs so the same source
// file can be compiled unconditionally.
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

void m3te_save_write(int unlocked, int best, int sfx, int music) {
#ifdef __EMSCRIPTEN__
    EM_ASM({
        try {
            localStorage.setItem("m3te.unlocked", String($0));
            localStorage.setItem("m3te.best", String($1));
            localStorage.setItem("m3te.sfx", String($2));
            localStorage.setItem("m3te.music", String($3));
        } catch (e) { /* private mode / disabled storage: keep session-only */ }
    }, unlocked, best, sfx, music);
#else
    (void)unlocked; (void)best; (void)sfx; (void)music;
#endif
}

int m3te_save_read_unlocked(void) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            var v = parseInt(localStorage.getItem("m3te.unlocked") || "0", 10);
            return isNaN(v) ? 0 : v;
        } catch (e) { return 0; }
    });
#else
    return 0;
#endif
}

int m3te_save_read_best(void) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            var v = parseInt(localStorage.getItem("m3te.best") || "0", 10);
            return isNaN(v) ? 0 : v;
        } catch (e) { return 0; }
    });
#else
    return 0;
#endif
}

// Missing key → 1 (on), matching save_defaults. Explicit "0" mutes.
int m3te_save_read_sfx(void) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            var raw = localStorage.getItem("m3te.sfx");
            if (raw === null) return 1;
            var v = parseInt(raw, 10);
            return isNaN(v) ? 1 : (v === 0 ? 0 : 1);
        } catch (e) { return 1; }
    });
#else
    return 1;
#endif
}

int m3te_save_read_music(void) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            var raw = localStorage.getItem("m3te.music");
            if (raw === null) return 1;
            var v = parseInt(raw, 10);
            return isNaN(v) ? 1 : (v === 0 ? 0 : 1);
        } catch (e) { return 1; }
    });
#else
    return 1;
#endif
}
