// SPDX-License-Identifier: Apache-2.0
// Optional CPython helper. Never borrows or writes to a live UVA slot.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

#ifdef Py_GIL_DISABLED
#error "This experiment requires GIL-enabled CPython."
#endif

static PyObject *pack(PyObject *self, PyObject *ids) {
    (void)self;
    // No coercion or user callbacks. Unusual values keep the Core path.
    if (!PyList_CheckExact(ids)) Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(ids);
    if (n > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(int32_t)) Py_RETURN_NONE;
    PyObject *buf = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(int32_t));
    if (buf == NULL) return NULL;
    char *out = PyBytes_AS_STRING(buf);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *item = PyList_GET_ITEM(ids, i);
        if (!PyLong_CheckExact(item)) goto fallback;
        int overflow = 0;
        const long x = PyLong_AsLongAndOverflow(item, &overflow);
        if (x == -1 && PyErr_Occurred()) {
            Py_DECREF(buf);
            return NULL;
        }
        if (overflow || x < 0 || x > INT32_MAX) goto fallback;
        const int32_t value = (int32_t)x;
        memcpy(out + i * sizeof(value), &value, sizeof(value));
    }
    return buf;

fallback:
    Py_DECREF(buf);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"pack", pack, METH_O, "Return native int32 bytes for a list of token IDs, or None."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_hy4_ids", NULL, -1, methods, NULL, NULL, NULL, NULL
};
PyMODINIT_FUNC PyInit__hy4_ids(void) { return PyModule_Create(&module); }
