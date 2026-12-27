using LinearAlgebra: dot, cross, I
using Symbolics: @register_symbolic, @register_derivative

# Direct calls match sqrt(a^2 + b^2) bit for bit. Symbolics expands (a*c)^2
# in the original expression, so the lowered model can differ by rounding.
norm2(a, b) = sqrt(a^2 + b^2)
@register_symbolic norm2(a::Real, b::Real)

# The norm itself is not differentiable at (0,0). This finite extension is
# used only inside the tire composite: for r = norm2(sx,sy) < 1e-6, ca/sa
# are O(r), the direction-blended force characteristic f_c is O(r), and
# f_c*ca / f_c*sa are O(r^2), with true zero slip derivatives at the origin.
# At fixed zero load they vanish identically. Tests cover the composite with
# both zero and unit blend, not a fictitious derivative of the norm alone.
function norm2_partial(a, b, i)
    a, b = float.(promote(a, b))
    n = norm2(a, b)
    iszero(n) && return zero(n)
    return (i == 1 ? a : b) / n
end
@register_symbolic norm2_partial(a::Real, b::Real, i::Int)
@register_derivative norm2(a, b) 1 norm2_partial(a, b, 1)
@register_derivative norm2(a, b) 2 norm2_partial(a, b, 2)

"""
    interp1(xs, ys, x)

Piecewise-linear interpolation of the table `(xs, ys)` at `x`, clamped to the
table's end values outside the grid. `xs` must be sorted ascending. Registered
symbolically so tables can be regular parameter vectors in equations.
"""
function interp1(xs, ys, x)
    n = length(xs)
    isnan(x) && return float(x) # propagate NaN probes instead of indexing out of bounds
    x <= xs[1] && return float(ys[1])
    x >= xs[n] && return float(ys[n])
    i = searchsortedlast(xs, x)
    x1, x2 = xs[i], xs[i + 1]
    y1, y2 = ys[i], ys[i + 1]
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)
end
@register_symbolic interp1(xs::AbstractVector, ys::AbstractVector, x::Real)

# The tables are parameters, not unknowns. Interior knots use the right segment
# (as searchsortedlast does in interp1); the clamped endpoints use slope zero.
# Preserve interp1's NaN probe behaviour before doing any table lookup.
# Symbolics does not yet differentiate calls with array arguments, so
# ODEProblem(...; jac = true) still fails for the engine model with current
# Symbolics; this rule serves code that applies it argument by argument.
function interp1_dx(xs, ys, x)
    T = float(promote_type(eltype(xs), eltype(ys), typeof(x)))
    isnan(x) && return T(x)
    (x <= xs[1] || x >= xs[length(xs)]) && return zero(T)
    i = searchsortedlast(xs, x)
    return T((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]))
end
@register_symbolic interp1_dx(xs::AbstractVector, ys::AbstractVector, x::Real)
@register_derivative interp1(xs, ys, x) 3 interp1_dx(xs, ys, x)

# The TMeasy functions below are ported from Project Chrono's ChTMeasyTire
# (BSD-3-Clause, Copyright (c) 2016, Project Chrono Development Team); see
# LICENSE-Chrono.txt at the root of this demo.

"""
    tmeasy_force(s, df0, sm, fm, ss, fs)

TMeasy tire characteristic: force magnitude as a function of the combined slip
`s`, parameterized by the initial slope `df0`, the maximum force `fm` at slip
`sm`, and the full-sliding force `fs` reached at slip `ss`. Piecewise: a
rational adhesion curve up to `sm`, two blended parabolas (or a cubic fallback)
between `sm` and `ss`, and the constant sliding force beyond `ss`. Registered
symbolically since it is only C1.
"""
function tmeasy_force(s, df0, sm, fm, ss, fs)
    df0loc = sm > 0 ? max(2 * fm / sm, df0) : zero(df0)
    if s > 0 && df0loc > 0
        if s > ss # full sliding
            return float(fs)
        elseif s < sm # adhesion
            p = df0loc * sm / fm - 2
            sn = s / sm
            dn = 1 + (sn + p) * sn
            return df0loc * sm * sn / dn
        else
            a = (fm / sm)^2 / (df0loc * sm)
            sstar = sm + (fm - fs) / (a * (ss - sm))
            if sstar <= ss # two parabolas
                if s <= sstar
                    return fm - a * (s - sm)^2
                else
                    b = a * (sstar - sm) / (ss - sstar)
                    return fs + b * (ss - s)^2
                end
            else # cubic fallback
                sn = (s - sm) / (ss - sm)
                return fm - (fm - fs) * sn^2 * (3 - 2 * sn)
            end
        end
    else
        return zero(float(fs))
    end
end
@register_symbolic tmeasy_force(s::Real, df0::Real, sm::Real, fm::Real, ss::Real, fs::Real)

# Scalar chain rule for one argument at a time; the literal index in each rule
# lets the compiler remove the unused seeds. No dual objects or heap buffers.
# Equality follows the primal branches, except s=0 uses the physical right
# derivative in the slip magnitude. At the max tie choose 2fm/sm (the first arm).
# At s=star=ss, s and ss use the left-side convention; the other arguments
# have the sliding-force partials because both parameter sides meet fs there.
function tmeasy_force_partial(s, df0, sm, fm, ss, fs, i)
    s, df0, sm, fm, ss, fs = float.(promote(s, df0, sm, fm, ss, fs))
    ds, dd, dm, df, de, dg = (i == 1), (i == 2), (i == 3), (i == 4), (i == 5), (i == 6)
    if sm > 0
        q = 2fm / sm
        if q >= df0
            d = q
            ddloc = 2df / sm - q * dm / sm
        else
            d, ddloc = df0, dd
        end
    else
        d, ddloc = zero(df0), zero(df0)
    end
    if s >= 0 && d > 0
        s > ss && return oftype(s, dg)
        if s < sm
            p = d * sm / fm - 2
            dp = (ddloc * sm + d * dm) / fm - (p + 2) * df / fm
            sn = s / sm
            dsn = ds / sm - sn * dm / sm
            dn = 1 + (sn + p) * sn
            ddn = (2sn + p) * dsn + sn * dp
            return (ddloc * s + d * ds) / dn - d * s * ddn / dn^2
        end
        a = (fm / sm)^2 / (d * sm)
        da = 2fm * df / (d * sm^3) - a * (ddloc / d + 3dm / sm)
        span, dspan = ss - sm, de - dm
        offset = (fm - fs) / (a * span)
        doffset = (df - dg) / (a * span) - offset * (da / a + dspan / span)
        star, dstar = sm + offset, dm + doffset
        s == star == ss && i != 1 && i != 5 && return oftype(s, dg)
        if star <= ss
            if s <= star
                return df - da * (s - sm)^2 - 2a * (s - sm) * (ds - dm)
            end
            b = a * (star - sm) / (ss - star)
            db = (da * (star - sm) + a * (dstar - dm)) / (ss - star) -
                b * (de - dstar) / (ss - star)
            return dg + db * (ss - s)^2 + 2b * (ss - s) * (de - ds)
        end
        sn = (s - sm) / span
        dsn = (ds - dm) / span - sn * dspan / span
        return df - (df - dg) * sn^2 * (3 - 2sn) - (fm - fs) * 6sn * (1 - sn) * dsn
    end
    return zero(float(fs))
end
@register_symbolic tmeasy_force_partial(s::Real, df0::Real, sm::Real, fm::Real, ss::Real, fs::Real, i::Int)
@register_derivative tmeasy_force(s, df0, sm, fm, ss, fs) 1 tmeasy_force_partial(s, df0, sm, fm, ss, fs, 1)
@register_derivative tmeasy_force(s, df0, sm, fm, ss, fs) 2 tmeasy_force_partial(s, df0, sm, fm, ss, fs, 2)
@register_derivative tmeasy_force(s, df0, sm, fm, ss, fs) 3 tmeasy_force_partial(s, df0, sm, fm, ss, fs, 3)
@register_derivative tmeasy_force(s, df0, sm, fm, ss, fs) 4 tmeasy_force_partial(s, df0, sm, fm, ss, fs, 4)
@register_derivative tmeasy_force(s, df0, sm, fm, ss, fs) 5 tmeasy_force_partial(s, df0, sm, fm, ss, fs, 5)
@register_derivative tmeasy_force(s, df0, sm, fm, ss, fs) 6 tmeasy_force_partial(s, df0, sm, fm, ss, fs, 6)

"""
    tmeasy_alignment_lever(sy_abs, nto0, synto0, syntoE)

TMeasy aligning-torque pseudo lever (normalized by the contact patch length)
as a function of the magnitude of the lateral slip `sy_abs`. `nto0` is the
lever at zero slip, `synto0` the slip where the lever crosses zero, and
`syntoE` the slip where it returns to zero after the negative (counter-steer)
region. Registered symbolically since it is only piecewise smooth.
"""
function tmeasy_alignment_lever(sy_abs, nto0, synto0, syntoE)
    syntoE_loc = max(syntoE, synto0)
    if sy_abs >= syntoE_loc
        return zero(float(nto0))
    end
    wf = synto0 / syntoE_loc
    if sy_abs <= synto0
        sy_n = sy_abs / synto0
        nto1 = nto0 * (1 - sy_n)
        nto2 = nto0 * (1 - (3 - 2 * sy_n) * sy_n^2)
        return (1 - wf) * nto1 + wf * nto2
    else
        sy_n = (syntoE_loc - sy_abs) / (syntoE_loc - synto0)
        return -nto0 * (1 - wf) * (sy_abs - synto0) / synto0 * sy_n^2
    end
end
@register_symbolic tmeasy_alignment_lever(sy_abs::Real, nto0::Real, synto0::Real, syntoE::Real)

# At the max tie choose syntoE, the first arm. At the end of the contact
# interval choose the zero (right) branch, matching the primal. At synto0
# choose the lower branch; for syntoE>synto0 its first derivatives agree.
function tmeasy_alignment_partial(s, n, z, e, i)
    s, n, z, e = float.(promote(s, n, z, e))
    ds, dn, dz, de = (i == 1), (i == 2), (i == 3), (i == 4)
    E, dE = e >= z ? (e, de) : (z, dz)
    s >= E && return zero(float(n))
    w = z / E
    dw = dz / E - w * dE / E
    if s <= z
        r = s / z
        dr = ds / z - r * dz / z
        a, da = n * (1 - r), dn * (1 - r) - n * dr
        b = n * (1 - (3 - 2r) * r^2)
        db = dn * (1 - (3 - 2r) * r^2) - n * 6r * (1 - r) * dr
        return (1 - w) * da + w * db + dw * (b - a)
    end
    r = (E - s) / (E - z)
    dr = (dE - ds) / (E - z) - r * (dE - dz) / (E - z)
    q = (s - z) / z
    dq = (ds - dz) / z - q * dz / z
    return (-dn * (1 - w) + n * dw) * q * r^2 -
        n * (1 - w) * (dq * r^2 + 2q * r * dr)
end
@register_symbolic tmeasy_alignment_partial(s::Real, n::Real, z::Real, e::Real, i::Int)
@register_derivative tmeasy_alignment_lever(s, n, z, e) 1 tmeasy_alignment_partial(s, n, z, e, 1)
@register_derivative tmeasy_alignment_lever(s, n, z, e) 2 tmeasy_alignment_partial(s, n, z, e, 2)
@register_derivative tmeasy_alignment_lever(s, n, z, e) 3 tmeasy_alignment_partial(s, n, z, e, 3)
@register_derivative tmeasy_alignment_lever(s, n, z, e) 4 tmeasy_alignment_partial(s, n, z, e, 4)

"""
    sine_step(x, x1, y1, x2, y2)

Smooth step from `y1` at `x <= x1` to `y2` at `x >= x2` using a half-cosine
blend in between (C1). Registered symbolically due to the clamped ends.
"""
function sine_step(x, x1, y1, x2, y2)
    x <= x1 && return float(y1)
    x >= x2 && return float(y2)
    return y1 + (y2 - y1) * (1 - cos(π * (x - x1) / (x2 - x1))) / 2
end
@register_symbolic sine_step(x::Real, x1::Real, y1::Real, x2::Real, y2::Real)

function sine_step_partial(x, x1, y1, x2, y2, i)
    x, x1, y1, x2, y2 = float.(promote(x, x1, y1, x2, y2))
    # Endpoints select the clamped branch, as in sine_step; the blend is C1.
    x <= x1 && return oftype(x, i == 3)
    x >= x2 && return oftype(x, i == 5)
    r = (x - x1) / (x2 - x1)
    dr = ((i == 1) - (i == 2) - r * ((i == 4) - (i == 2))) / (x2 - x1)
    blend = (1 - cos(π * r)) / 2
    return (i == 3) + ((i == 5) - (i == 3)) * blend +
        (y2 - y1) * sin(π * r) * π * dr / 2
end
@register_symbolic sine_step_partial(x::Real, x1::Real, y1::Real, x2::Real, y2::Real, i::Int)
@register_derivative sine_step(x, x1, y1, x2, y2) 1 sine_step_partial(x, x1, y1, x2, y2, 1)
@register_derivative sine_step(x, x1, y1, x2, y2) 2 sine_step_partial(x, x1, y1, x2, y2, 2)
@register_derivative sine_step(x, x1, y1, x2, y2) 3 sine_step_partial(x, x1, y1, x2, y2, 3)
@register_derivative sine_step(x, x1, y1, x2, y2) 4 sine_step_partial(x, x1, y1, x2, y2, 4)
@register_derivative sine_step(x, x1, y1, x2, y2) 5 sine_step_partial(x, x1, y1, x2, y2, 5)

"""
    align_transform(d0, d)

Transformation matrix of the minimal rotation that turns the unit vector `d0` into
the unit vector `d` (rotation about `d0 × d`). Returned in the convention of
frame orientations: it resolves a vector given in the rotated-from (world) frame in
the reference frame, so `align_transform(d0, d) * d == d0`. Smooth everywhere
except for antiparallel `d0` and `d`.
"""
function align_transform(d0, d)
    d0 = collect(d0); d = collect(d)
    K = MultibodyComponents.skew(cross(d0, d))
    collect(I(3) - K + K * K / (1 + dot(d0, d)))
end

"""
    spin_transform(e, angle)

Transformation matrix of a rotation by `angle` about the unit axis `e`.
"""
function spin_transform(e, angle)
    e = collect(e)
    ee = collect(e * e')
    ee + (I(3) - ee) * cos(angle) - MultibodyComponents.skew(e) * sin(angle)
end
