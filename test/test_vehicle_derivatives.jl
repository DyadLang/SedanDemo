using Test, Symbolics, SedanDemo
const DerivativeVC = SedanDemo.VehicleComponents

function central_partial(f, args, i; h = 2e-6 * max(1, abs(args[i])))
    plus = ntuple(j -> j == i ? args[j] + h : args[j], length(args))
    minus = ntuple(j -> j == i ? args[j] - h : args[j], length(args))
    return (f(plus...) - f(minus...)) / (2h)
end
function sided_partial(f, args, i, direction; h = direction * 2e-6 * max(1, abs(args[i])))
    a = ntuple(j -> j == i ? args[j] + h : args[j], length(args))
    b = ntuple(j -> j == i ? args[j] + 2h : args[j], length(args))
    return (-3f(args...) + 4f(a...) - f(b...)) / (2h)
end
function check_partials(f, df, points)
    for args in points, i in eachindex(args)
        @test (@inferred df(args..., i)) ≈ central_partial(f, args, i) rtol=3e-5 atol=2e-7
        @test allocation_check(df, (args..., i)) == 0
    end
end
function check_registration(f, df, args)
    @variables z[1:length(args)]
    zz = collect(z)
    expression = f(zz...)
    for i in eachindex(args)
        dex = Symbolics.derivative(expression, zz[i])
        fun = Symbolics.build_function(dex, zz; expression = Val(false))
        @test fun(collect(args)) ≈ df(args..., i)
    end
end
function allocation_check(f, args)
    f(args...)
    return @allocated f(args...)
end

function check_partial_types(df, points)
    for T in (Float32, Float64, BigFloat), point in points
        args = T.(point)
        for i in eachindex(args)
            @test (@inferred df(args..., i)) isa T
            T == Float64 && @test allocation_check(df, (args..., i)) == 0
            # Promote even when the wider argument is unused by this branch.
            for j in eachindex(args)
                mixed = ntuple(k -> k == j ? args[k] : Float32(args[k]), length(args))
                @test (@inferred df(mixed..., i)) isa T
            end
        end
    end
end

@testset "Vehicle registered derivatives" begin
    V = DerivativeVC
    @testset "interp1" begin
        xs, ys = [0., 1., 2., 4.], [2., 5., 3., 7.]
        f(x) = V.interp1(xs, ys, x)
        for x in (-1., .2, 1.5, 3., 5.)
            @test V.interp1_dx(xs, ys, x) ≈ central_partial(f, (x,), 1)
        end
        # Interior knots: right; lower/upper endpoints: exterior clamp.
        for (x, side) in ((0., -1), (1., 1), (2., 1), (4., 1))
            @test V.interp1_dx(xs, ys, x) ≈ sided_partial(f, (x,), 1, side) atol=1e-8
        end
        @test isnan(f(NaN)) && isnan(V.interp1_dx(xs, ys, NaN))
        @test V.interp1_dx(xs, ys, -Inf) == V.interp1_dx(xs, ys, Inf) == 0
        @variables x
        # Query the registered partial directly: the current Symbolics release
        # rejects array expressions before consulting it in derivative(...).
        dx = Symbolics.@derivative_rule V.interp1(xs, ys, x) 3
        fun = Symbolics.build_function(dx, x; expression = Val(false))
        @test fun(.5) == 3
        @test allocation_check(V.interp1_dx, (xs, ys, .5)) == 0
        for T in (Float32, Float64, BigFloat), x in (-1., 0., .5, 1., 4., 5., NaN)
            for (xx, yy, probe) in ((T.(xs), T.(ys), T(x)),
                    (T.(xs), Float32.(ys), Float32(x)),
                    (Float32.(xs), T.(ys), Float32(x)),
                    (Float32.(xs), Float32.(ys), T(x)))
                @test (@inferred V.interp1_dx(xx, yy, probe)) isa T
            end
        end
    end
    @testset "force: all six arguments" begin
        # Both max arms, adhesion, both parabolas, cubic fallback and sliding.
        points = [(s, d, .2, 1., .8, .6) for d in (5., 20., 200.)
            for s in (-.1, .03, .15, .22, .28, .5, .75, .95)]
        check_partials(V.tmeasy_force, V.tmeasy_force_partial, points)
        check_partial_types(V.tmeasy_force_partial, [points;
            [(0., 20., .2, 1., .8, .6), (.1, 20., 0., 1., .8, .6),
             (.75, 64., .25, 1., .75, .75)]])
        check_registration(V.tmeasy_force, V.tmeasy_force_partial, (.12, 20., .2, 1., .8, .6))
        # At zero magnitude select the physical right derivative, not the
        # constant zero extension on the negative-slip half line.
        args = (0., 20., .2, 1., .8, .6)
        @test V.tmeasy_force_partial(args..., 1) == 20
        @test V.tmeasy_force_partial(args..., 1) ≈ sided_partial(V.tmeasy_force, args, 1, 1) rtol=1e-7
        @test all(i -> V.tmeasy_force_partial(args..., i) == 0, 2:6)
        a = (1 / .2)^2 / (20 * .2)
        star = .2 + (1 - .6) / (a * (.8 - .2))
        for s in (.2, star, .8)
            args = (s, 20., .2, 1., .8, .6)
            for i in 1:6
                @test V.tmeasy_force_partial(args..., i) ≈ sided_partial(V.tmeasy_force, args, i, -1) rtol=1e-4 atol=2e-7
            end
        end
        # max tie: parameter direction chooses the first max arm 2fm/sm.
        args = (.1, 10., .2, 1., .8, .6)
        for (i, side) in ((2, -1), (3, -1), (4, 1))
            @test V.tmeasy_force_partial(args..., i) ≈ sided_partial(V.tmeasy_force, args, i, side) rtol=1e-5 atol=2e-7
        end
        # At star=ss and interior s, the parabola and cubic values differ:
        # the primal is discontinuous in the parameters; partials follow the
        # selected two-parabola branch (increasing fs), matching primal <=.
        # Binary-exact inputs keep star==ss exact in floating-point arithmetic.
        args = (.5, 64., .25, 1., .75, .75)
        @test V.tmeasy_force_partial(args..., 6) ≈ sided_partial(V.tmeasy_force, args, 6, 1) rtol=1e-5 atol=1e-8
        edge = (.75, 64., .25, 1., .75, .75)
        @test V.tmeasy_force_partial(edge..., 1) ≈ sided_partial(V.tmeasy_force, edge, 1, -1) rtol=1e-5
        setprecision(BigFloat, 256) do
            # Binary-exact junctions; a tiny step isolates both parameter sides.
            h = big"1e-30"
            endpoint = BigFloat.(edge)
            for (i, expected) in enumerate((-1, 0, 0, 0, 0, 1))
                @test V.tmeasy_force_partial(endpoint..., i) == expected
            end
            for point in ((.75, 64., .25, 1., .75, .75),
                    (.25, 64., .25, 1., .75, .75),
                    (.75, 64., .25, 1., .75, .875),
                    (.25, 64., .25, 1., .75, 0.),
                    (.75, 64., .25, 1., .75, 0.))
                args = BigFloat.(point)
                for i in 1:6, side in (-1, 1)
                    # At the coincident endpoint only s and ss use a side
                    # convention; all other listed junction partials agree.
                    point[1] == point[5] && point[6] == .75 &&
                        i in (1, 5) && side == 1 && continue
                    fd = sided_partial(V.tmeasy_force, args, i, side; h=side*h)
                    @test V.tmeasy_force_partial(args..., i) ≈ fd rtol=big"1e-25" atol=big"1e-25"
                end
            end
            for s in (-.125, 0., .125, .25, .3, .5, .75, 1.)
                args = BigFloat.((s, 8., .25, 1., .75, .75))
                for (i, sides) in ((1, s == 0 ? (1,) : (-1, 1)),
                        (2, (-1,)), (3, (-1,)), (4, (1,)),
                        (5, (-1, 1)), (6, (-1, 1))), side in sides
                    fd = sided_partial(V.tmeasy_force, args, i, side; h=side*h)
                    @test V.tmeasy_force_partial(args..., i) ≈ fd rtol=big"1e-25" atol=big"1e-25"
                end
            end
        end
        for i in 1:6
            @test allocation_check(V.tmeasy_force_partial, (.12, 20., .2, 1., .8, .6, i)) == 0
        end
    end
    @testset "alignment: all four arguments" begin
        points = [(s, .15, .1, e) for e in (.08, .3) for s in (.0, .03, .09, .15, .25, .4)
            if s != .1 && s != e]
        check_partials(V.tmeasy_alignment_lever, V.tmeasy_alignment_partial, points)
        check_partial_types(V.tmeasy_alignment_partial, [points; [(.1, .15, .1, .1)]])
        check_registration(V.tmeasy_alignment_lever, V.tmeasy_alignment_partial, (.04, .15, .1, .3))
        for s in (0., .1, .3), i in 1:4
            args = (s, .15, .1, .3)
            side = s == 0. || s == .3 ? 1 : -1
            @test V.tmeasy_alignment_partial(args..., i) ≈ sided_partial(V.tmeasy_alignment_lever, args, i, side) rtol=1e-4 atol=2e-7
        end
        # max tie selects e, not z: e from above, z from below.
        for (i, side) in ((3, -1), (4, 1))
            args = (.04, .15, .1, .1)
            @test V.tmeasy_alignment_partial(args..., i) ≈ sided_partial(V.tmeasy_alignment_lever, args, i, side) rtol=1e-5
        end
        for i in 1:4
            @test allocation_check(V.tmeasy_alignment_partial, (.04, .15, .1, .3, i)) == 0
        end
    end
    @testset "sine step: all five arguments" begin
        points = [(x, 1., 2., 3., 5.) for x in (0., 1.2, 2., 2.8, 4.)]
        check_partials(V.sine_step, V.sine_step_partial, points)
        check_partial_types(V.sine_step_partial, [points; [(1., 1., 2., 3., 5.), (3., 1., 2., 3., 5.)]])
        check_registration(V.sine_step, V.sine_step_partial, (2., 1., 2., 3., 5.))
        for x in (1., 3.), i in 1:5
            args = (x, 1., 2., 3., 5.)
            @test V.sine_step_partial(args..., i) ≈ sided_partial(V.sine_step, args, i, x == 1 ? -1 : 1) atol=1e-7
        end
        for i in 1:5
            @test allocation_check(V.sine_step_partial, (2., 1., 2., 3., 5., i)) == 0
        end
    end
end
