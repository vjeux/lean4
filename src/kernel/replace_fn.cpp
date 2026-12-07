/*
Copyright (c) 2013-2014 Microsoft Corporation. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.

Author: Leonardo de Moura
*/
#include <vector>
#include <memory>
#include <utility>
#include <unordered_map>
#include <cstdlib>
#include "runtime/hash.h"
#include "kernel/replace_fn.h"
#include "util/alloc.h"

namespace lean {

/**
   \brief Open-addressing (linear probing) cache from `(object, offset)` to an expression, used to
   memoize the traversals below on shared subterms. It replaces a node-based `std::unordered_map`,
   whose per-entry allocation and pointer chasing dominated the cost of `instantiate`, `abstract`,
   and friends on large terms. Keys are borrowed (the traversed expression keeps them alive);
   values are owned references.
*/
class replace_cache {
    struct entry {
        lean_object * m_key;    // `nullptr` marks an empty slot
        unsigned      m_offset;
        lean_object * m_value;
    };
    entry * m_table = nullptr;
    size_t  m_mask  = 0; // capacity - 1; the capacity is a power of two
    size_t  m_size  = 0;

    static size_t slot(lean_object * k, unsigned offset) {
        return static_cast<size_t>(hash(reinterpret_cast<uint64>(k) >> 3, offset));
    }

    void place(entry const & e) {
        size_t i = slot(e.m_key, e.m_offset) & m_mask;
        while (m_table[i].m_key) i = (i + 1) & m_mask;
        m_table[i] = e;
    }

    void grow() {
        entry * old     = m_table;
        size_t old_cap  = old ? m_mask + 1 : 0;
        size_t new_cap  = old ? 2 * old_cap : 64;
        m_table = static_cast<entry *>(calloc(new_cap, sizeof(entry)));
        if (!m_table) throw std::bad_alloc();
        m_mask = new_cap - 1;
        for (size_t i = 0; i < old_cap; i++)
            if (old[i].m_key) place(old[i]);
        free(old);
    }
public:
    replace_cache() {}
    replace_cache(replace_cache const &) = delete;
    replace_cache & operator=(replace_cache const &) = delete;
    ~replace_cache() {
        if (m_table) {
            for (size_t i = 0; i <= m_mask; i++)
                if (m_table[i].m_key) lean_dec(m_table[i].m_value);
            free(m_table);
        }
    }

    /** \brief Return the cached value (borrowed), or `nullptr`. */
    lean_object * find(lean_object * k, unsigned offset) const {
        if (!m_table) return nullptr;
        size_t i = slot(k, offset) & m_mask;
        while (true) {
            entry const & e = m_table[i];
            if (e.m_key == k && e.m_offset == offset) return e.m_value;
            if (!e.m_key) return nullptr;
            i = (i + 1) & m_mask;
        }
    }

    /** \brief Cache `v` for the key unless the key is already present (like `std::unordered_map::insert`). */
    void insert(lean_object * k, unsigned offset, expr const & v) {
        if (2 * (m_size + 1) > (m_table ? m_mask + 1 : 0)) grow();
        size_t i = slot(k, offset) & m_mask;
        while (m_table[i].m_key) {
            if (m_table[i].m_key == k && m_table[i].m_offset == offset) return;
            i = (i + 1) & m_mask;
        }
        lean_inc(v.raw());
        m_table[i] = entry{k, offset, v.raw()};
        m_size++;
    }
};

class replace_rec_fn {
    replace_cache                                         m_cache;
    std::function<optional<expr>(expr const &, unsigned)> m_f;
    bool                                                  m_use_cache;

    expr save_result(expr const & e, unsigned offset, expr r, bool shared) {
        if (shared)
            m_cache.insert(e.raw(), offset, r);
        return r;
    }

    expr apply(expr const & e, unsigned offset) {
        bool shared = false;
        if (m_use_cache && !is_likely_unshared(e)) {
            if (lean_object * r = m_cache.find(e.raw(), offset))
                return expr(r, true);
            shared = true;
        }
        if (optional<expr> r = m_f(e, offset)) {
            return save_result(e, offset, std::move(*r), shared);
        } else {
            switch (e.kind()) {
            case expr_kind::Const: case expr_kind::Sort:
            case expr_kind::BVar:  case expr_kind::Lit:
            case expr_kind::MVar:  case expr_kind::FVar:
                return save_result(e, offset, e, shared);
            case expr_kind::MData: {
                expr new_e = apply(mdata_expr(e), offset);
                return save_result(e, offset, update_mdata(e, new_e), shared);
            }
            case expr_kind::Proj: {
                expr new_e = apply(proj_expr(e), offset);
                return save_result(e, offset, update_proj(e, new_e), shared);
            }
            case expr_kind::App: {
                expr new_f = apply(app_fn(e), offset);
                expr new_a = apply(app_arg(e), offset);
                return save_result(e, offset, update_app(e, new_f, new_a), shared);
            }
            case expr_kind::Pi: case expr_kind::Lambda: {
                expr new_d = apply(binding_domain(e), offset);
                expr new_b = apply(binding_body(e), offset+1);
                return save_result(e, offset, update_binding(e, new_d, new_b), shared);
            }
            case expr_kind::Let: {
                expr new_t = apply(let_type(e), offset);
                expr new_v = apply(let_value(e), offset);
                expr new_b = apply(let_body(e), offset+1);
                return save_result(e, offset, update_let(e, new_t, new_v, new_b), shared);
            }
            }
            lean_unreachable();
        }
    }
public:
    template<typename F>
    replace_rec_fn(F const & f, bool use_cache):m_f(f), m_use_cache(use_cache) {}

    expr operator()(expr const & e) { return apply(e, 0); }
};

expr replace(expr const & e, std::function<optional<expr>(expr const &, unsigned)> const & f, bool use_cache) {
    return replace_rec_fn(f, use_cache)(e);
}

class replace_fn {
    replace_cache m_cache;
    lean_object * m_f;

    expr save_result(expr const & e, expr const & r, bool shared) {
        if (shared)
            m_cache.insert(e.raw(), 0, r);
        return r;
    }

    expr apply(expr const & e) {
        bool shared = false;
        if (is_shared(e)) {
            if (lean_object * r = m_cache.find(e.raw(), 0))
                return expr(r, true);
            shared = true;
        }

        lean_inc(e.raw());
        lean_inc_ref(m_f);
        lean_object * r = lean_apply_1(m_f, e.raw());
        if (!lean_is_scalar(r)) {
            expr e_new(lean_ctor_get(r, 0), true);
            lean_dec_ref(r);
            return save_result(e, e_new, shared);
        }

        switch (e.kind()) {
        case expr_kind::Const: case expr_kind::Sort:
        case expr_kind::BVar:  case expr_kind::Lit:
        case expr_kind::MVar:  case expr_kind::FVar:
            return save_result(e, e, shared);
        case expr_kind::MData: {
            expr new_e = apply(mdata_expr(e));
            return save_result(e, update_mdata(e, new_e), shared);
        }
        case expr_kind::Proj: {
            expr new_e = apply(proj_expr(e));
            return save_result(e, update_proj(e, new_e), shared);
        }
        case expr_kind::App: {
            expr new_f = apply(app_fn(e));
            expr new_a = apply(app_arg(e));
            return save_result(e, update_app(e, new_f, new_a), shared);
        }
        case expr_kind::Pi: case expr_kind::Lambda: {
            expr new_d = apply(binding_domain(e));
            expr new_b = apply(binding_body(e));
            return save_result(e, update_binding(e, new_d, new_b), shared);
        }
        case expr_kind::Let: {
            expr new_t = apply(let_type(e));
            expr new_v = apply(let_value(e));
            expr new_b = apply(let_body(e));
            return save_result(e, update_let(e, new_t, new_v, new_b), shared);
        }}
        lean_unreachable();
    }
public:
    replace_fn(lean_object * f):m_f(f) {}
    expr operator()(expr const & e) { return apply(e); }
};

extern "C" LEAN_EXPORT obj_res lean_replace_expr(b_obj_arg f, b_obj_arg e) {
    expr r = replace_fn(f)(TO_REF(expr, e));
    return r.steal();
}
}
