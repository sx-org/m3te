#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

int m3te_save_write_str(const char *data) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            localStorage.setItem("m3te.v2.save", UTF8ToString($0));
            return 1;
        } catch (e) {
            return 0;
        }
    }, data);
#else
    (void)data;
    return 0;
#endif
}

int m3te_save_read_len(void) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            var s = localStorage.getItem("m3te.v2.save");
            if (s === null) return 0;
            return lengthBytesUTF8(s);
        } catch (e) {
            return 0;
        }
    });
#else
    return 0;
#endif
}

int m3te_save_read_into(char *dst, int max_bytes) {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        try {
            var s = localStorage.getItem("m3te.v2.save");
            if (s === null || $1 <= 0) return 0;
            var n = lengthBytesUTF8(s);
            if (n >= $1) return 0;
            stringToUTF8(s, $0, $1);
            return n;
        } catch (e) {
            return 0;
        }
    }, dst, max_bytes);
#else
    (void)dst;
    (void)max_bytes;
    return 0;
#endif
}
