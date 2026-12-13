#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

int m3te_save_write_str(const char *data, int design) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            localStorage.setItem($1 ? "m3te.design" : "m3te.v2.save", UTF8ToString($0));
            return 1;
        } catch (e) {
            return 0;
        }
    }, data, design);
#else
    (void)data;
    return 0;
#endif
}

int m3te_save_read_len(int design) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            var s = localStorage.getItem($0 ? "m3te.design" : "m3te.v2.save");
            if (s === null) return 0;
            return lengthBytesUTF8(s);
        } catch (e) {
            return 0;
        }
    }, design);
#else
    return 0;
#endif
}

int m3te_save_read_into(char *dst, int max_bytes, int design) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            var s = localStorage.getItem($2 ? "m3te.design" : "m3te.v2.save");
            if (s === null || $1 <= 0) return 0;
            var n = lengthBytesUTF8(s);
            if (n >= $1) return 0;
            stringToUTF8(s, $0, $1);
            return n;
        } catch (e) {
            return 0;
        }
    }, dst, max_bytes, design);
#else
    (void)dst;
    (void)max_bytes;
    return 0;
#endif
}
