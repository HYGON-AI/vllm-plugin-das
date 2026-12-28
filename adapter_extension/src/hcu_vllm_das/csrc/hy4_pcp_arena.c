// SPDX-License-Identifier: Apache-2.0
// CPython 3.12 uses its arena API for 32 KiB interpreter data-stack chunks.
// Retain up to 8 chunks in this worker. Every pointer comes from the same
// original allocator. No malloc interposition, device allocation or global IPC.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdatomic.h>
#include <string.h>

#if PY_VERSION_HEX < 0x030c0000 || PY_VERSION_HEX >= 0x030d0000
#error "HY4 PCP arena reuse is qualified only on standard CPython 3.12"
#endif

enum { CHUNK = 32768, CAPACITY = 8 };
static PyObjectArenaAllocator parent;
static _Atomic(void *) slots[CAPACITY];
static _Atomic unsigned long long requests, hits, returns, released;
static _Atomic int enabled;
static int installed;

static void *acquire(void *context, size_t n) {
    (void)context;
    if (n == CHUNK && atomic_load(&enabled)) {
        atomic_fetch_add(&requests, 1);
        for (size_t i = 0; i < CAPACITY; ++i) {
            void *p = atomic_exchange(&slots[i], NULL);
            if (p != NULL) {
                atomic_fetch_add(&hits, 1);
                return memset(p, 0, n);
            }
        }
    }
    return parent.alloc(parent.ctx, n);
}

static void drain_one(size_t i) {
    void *p = atomic_exchange(&slots[i], NULL);
    if (p != NULL) {
        parent.free(parent.ctx, p, CHUNK);
        atomic_fetch_add(&released, 1);
    }
}

static void release(void *context, void *p, size_t n) {
    (void)context;
    if (p != NULL && n == CHUNK && atomic_load(&enabled)) {
        for (size_t i = 0; i < CAPACITY; ++i) {
            void *expected = NULL;
            if (atomic_compare_exchange_strong(&slots[i], &expected, p)) {
                atomic_fetch_add(&returns, 1);
                // A concurrent disable may have drained this slot just before
                // our return. The atomic exchange still has a single owner.
                if (!atomic_load(&enabled)) drain_one(i);
                return;
            }
        }
    }
    parent.free(parent.ctx, p, n);
}

static PyObject *configure(PyObject *self, PyObject *value) {
    if (!PyBool_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "expected a bool");
        return NULL;
    }
    if (value == Py_True && !installed) {
        if (!atomic_is_lock_free(&slots[0]) || !atomic_is_lock_free(&requests)) {
            PyErr_SetString(PyExc_RuntimeError, "lock-free atomics required");
            return NULL;
        }
        PyObject_GetArenaAllocator(&parent);
        if (!parent.alloc || !parent.free || parent.alloc == acquire) {
            PyErr_SetString(PyExc_RuntimeError, "incompatible CPython arena allocator");
            return NULL;
        }
        PyObjectArenaAllocator wrapper = {NULL, acquire, release};
        PyObject_SetArenaAllocator(&wrapper);
        installed = 1;
    }
    atomic_store(&enabled, value == Py_True);
    if (value == Py_False)
        for (size_t i = 0; i < CAPACITY; ++i) drain_one(i);
    Py_RETURN_NONE;
}

static PyObject *stats(PyObject *self, PyObject *ignored) {
    int stored = 0;
    for (size_t i = 0; i < CAPACITY; ++i)
        stored += atomic_load(&slots[i]) != NULL;
    return Py_BuildValue("{s:i,s:K,s:K,s:K,s:K,s:i}",
                         "enabled", atomic_load(&enabled),
                         "alloc32", atomic_load(&requests),
                         "reused", atomic_load(&hits),
                         "returned", atomic_load(&returns),
                         "released", atomic_load(&released),
                         "slots", stored);
}

static PyMethodDef methods[] = {
    {"enable", configure, METH_O, "Toggle bounded reuse in this interpreter process."},
    {"stats", stats, METH_NOARGS, "Read the worker's arena reuse counters."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_hy4_pcp_arena", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__hy4_pcp_arena(void) { return PyModule_Create(&module); }
