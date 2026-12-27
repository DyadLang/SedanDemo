using Test, Symbolics, SedanDemo
const NormVC = SedanDemo.VehicleComponents
norm_allocated(f, args) = (f(args...); @allocated f(args...))

# Actual passenger-car curve constants from TMeasyWheelJoint. q is held fixed
# when differentiating slip, but remains symbolic until numerical evaluation.
function slip_force_pair(sx, sy, q, blend, n = NormVC.norm2)
    pn = 3580.65
    quadratic(a, b) = q * (2a - b/2 - (a-b/2)*q)
    dfx = quadratic(18.3741pn, 19.4669*2pn)
    dfy = quadratic(15.9826pn, 12.8509*2pn)
    fxm = quadratic(1.1292pn, 1.0896*2pn)
    fym = quadratic(1.0009pn, .91367*2pn)
    fxs = quadratic(.80149pn, .76917*2pn)
    fys = quadratic(.8336pn, .77336*2pn)
    smx, smy = .13913, .14852 + (.18504-.14852)*(q-1)
    ssx, ssy = .66667, .96524 + (1.0714-.96524)*(q-1)
    sc = n(sx, sy)
    ca, sa = sx / max(sc, 1e-6), sy / max(sc, 1e-6)
    fc = NormVC.tmeasy_force(sc, n(dfx*ca, dfy*sa), n(smx*ca,smy*sa),
        n(fxm*ca,fym*sa), n(ssx*ca,ssy*sa), n(fxs*ca,fys*sa))
    return [blend*fc*ca, blend*fc*sa]
end

@testset "norm2 tire composite" begin
    V = NormVC
    oldnorm(a,b) = sqrt(a^2+b^2)
    # Direct numerical calls preserve bits; Symbolics expands products squared
    # in the original expression, so lowered models may differ by rounding.
    for a in (0., -0., .3, -2., 1e-180, 1e150, Inf, NaN), b in (0., -.4, 1e-180, Inf)
        @test reinterpret(UInt64,V.norm2(a,b)) == reinterpret(UInt64,oldnorm(a,b))
    end
    for a in (-2., 0., .3), b in (-.4, .7), i in 1:2
        h=1e-6
        fd=i==1 ? (oldnorm(a+h,b)-oldnorm(a-h,b))/(2h) : (oldnorm(a,b+h)-oldnorm(a,b-h))/(2h)
        @test V.norm2_partial(a,b,i) ≈ fd rtol=1e-6 atol=1e-9
    end
    @test V.norm2_partial(0.,0.,1) == V.norm2_partial(0.,0.,2) == 0.
    @test (@inferred V.norm2_partial(0.,0.,1)) === 0.
    V.norm2_partial(0.,0.,1)
    @test norm_allocated(V.norm2_partial, (0.,0.,1)) == 0
    for T in (Float32, Float64, BigFloat), (a, b) in ((0., 0.), (.3, -.4)), i in 1:2
        for args in ((T(a), T(b)), (T(a), Float32(b)), (Float32(a), T(b)))
            @test (@inferred V.norm2_partial(args..., i)) isa T
            T == Float64 && @test norm_allocated(V.norm2_partial, (args..., i)) == 0
        end
    end
    @variables sx sy q blend
    expression = slip_force_pair(sx,sy,q,blend)
    J = first(Symbolics.build_function(Symbolics.jacobian(expression,[sx,sy]), sx,sy,q,blend; expression=Val(false)))
    for load in (0., .5, 1., 2.), weight in (0., 1.)
        @test all(iszero, J(0.,0.,load,weight))
        @test all(isfinite, J(0.,0.,load,weight))
        # The norm itself has no derivative at zero. The composite does:
        # central slopes are O(h); Richardson removes that leading term.
        for direction in ((1.,0.), (0.,1.), (.6,.8))
            slopes = [begin
                p = slip_force_pair((h .* direction)...,load,weight)
                m = slip_force_pair((-h .* direction)...,load,weight)
                (p-m)/(2h)
            end for h in (1e-9,1e-10,1e-11)]
            @test all(isfinite, reduce(vcat,slopes))
            @test slopes[2] ≈ .1 .* slopes[1] rtol=1e-8 atol=1e-12
            @test slopes[3] ≈ .1 .* slopes[2] rtol=1e-8 atol=1e-12
            @test (10 .* slopes[2] - slopes[1]) ./ 9 ≈ zeros(2) atol=1e-8
        end
        for r in (1e-9,1e-7,5e-7,2e-6,1e-4,.01,.2,1.), angle in (0.,pi/6,pi/2,-pi/3)
            x,y=r*cos(angle),r*sin(angle)
            @test all(isfinite,J(x,y,load,weight))
            @test isequal(slip_force_pair(x,y,load,weight),slip_force_pair(x,y,load,weight,oldnorm))
            for factor in (1e-3,1e-4,1e-5), k in 1:2
                h=factor*r
                dx,dy=k==1 ? (h,0.) : (0.,h)
                fd=(slip_force_pair(x+dx,y+dy,load,weight)-slip_force_pair(x-dx,y-dy,load,weight))/(2h)
                @test J(x,y,load,weight)[:,k] ≈ fd rtol=5e-5 atol=1e-7
            end
        end
    end
end
