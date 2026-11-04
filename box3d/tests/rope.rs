// `.into()` on f32 coordinates is identity in single precision but converts to
// f64 with the `double-precision` feature.
#![allow(clippy::useless_conversion, clippy::unnecessary_cast)]

use box3d::*;

const DT: f32 = 1.0 / 60.0;
const SUBSTEPS: i32 = 4;

fn world() -> World {
    World::new(&WorldDef::default()).expect("world")
}

/// A 0.5 m box of 25 kg at `p`.
fn load(w: &mut World, p: Pos) -> BodyId {
    let b = w.create_body(&BodyDef::dynamic(p));
    w.create_box_shape(b, &ShapeDef::default().density(200.0), Vec3::splat(0.25));
    b
}

fn settle(w: &mut World, steps: usize) {
    for _ in 0..steps {
        w.step(DT, SUBSTEPS);
    }
}

fn gravity(w: &World) -> f32 {
    -w.gravity().y
}

#[test]
fn rope_hangs_at_its_length_and_carries_the_weight() {
    let mut w = world();
    let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let b = load(&mut w, Pos::new(0.0, 9.0, 0.0));
    let rope = w.create_rope_joint(&RopeJointDef::new(ceiling, b).path(&[(Vec3::ZERO, false), (Vec3::ZERO, true)]).length(3.0));
    assert_eq!(w.joint_type(rope), JointType::Rope);
    assert_eq!(RopeJointId::from_joint(&w, rope.joint()), Some(rope));

    // Slack: free fall, no tension.
    settle(&mut w, 10);
    assert!(w.body_linear_velocity(b).y < -1.5, "slack rope lets the load fall");

    settle(&mut w, 240);
    let y = w.body_position(b).y as f32;
    let weight = w.body_mass(b) * gravity(&w);
    println!("hang y = {y}, tension = {}, weight = {weight}", rope.tension(&w));
    assert!((y - 7.0).abs() < 0.02, "hangs 3 m below the ceiling, got {y}");
    assert!((rope.tension(&w) - weight).abs() < 0.02 * weight, "tension carries the weight");
    assert!((rope.current_length(&w) - 3.0).abs() < 0.02);

    // Winch in.
    rope.set_length(&mut w, 1.5);
    w.set_body_awake(b, true);
    settle(&mut w, 240);
    let y = w.body_position(b).y as f32;
    assert!((y - 8.5).abs() < 0.02, "winched to 1.5 m, got {y}");
}

#[test]
fn rope_over_a_sheave_shares_one_tension() {
    // End fixed on the ceiling at x = -2, over a sheave at the origin of the
    // ceiling's top, down to the load: 2 m across, the rest hangs.
    let mut w = world();
    let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let b = load(&mut w, Pos::new(0.0, 8.0, 0.0));
    let path = [(Vec3::new(-2.0, 0.0, 0.0), false), (Vec3::ZERO, false), (Vec3::ZERO, true)];
    let rope = w.create_rope_joint(&RopeJointDef::new(ceiling, b).path(&path).length(5.0));
    settle(&mut w, 300);
    let p = w.body_position(b);
    println!("sheave hang = {p:?}, tension = {}", rope.tension(&w));
    assert!((p.y as f32 - 7.0).abs() < 0.02, "5 m less the 2 m across hangs 3 m, got {}", p.y);
    assert!((p.x as f32).abs() < 0.02, "hangs straight below the sheave");
    let weight = w.body_mass(b) * gravity(&w);
    assert!((rope.tension(&w) - weight).abs() < 0.02 * weight);

    let mut points = Vec::new();
    rope.world_points(&w, &mut points);
    assert_eq!(points.len(), 3);
    assert!((points[0] - Pos::new(-2.0, 10.0, 0.0)).length() < 1e-4);
}

#[test]
fn block_and_tackle_halves_the_pull() {
    // Lifting block: the rope runs from the ceiling down under a sheave on the
    // load and back up; both legs carry the load, each with half its weight.
    let mut w = world();
    let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let b = load(&mut w, Pos::new(0.0, 8.0, 0.0));
    let path = [
        (Vec3::new(-0.25, 0.0, 0.0), false),
        (Vec3::new(-0.25, 0.25, 0.0), true),
        (Vec3::new(0.25, 0.25, 0.0), true),
        (Vec3::new(0.25, 0.0, 0.0), false),
    ];
    let rope = w.create_rope_joint(&RopeJointDef::new(ceiling, b).path(&path).length(4.5));
    settle(&mut w, 300);
    let y = w.body_position(b).y as f32;
    let weight = w.body_mass(b) * gravity(&w);
    println!("tackle y = {y}, tension = {} of weight {weight}", rope.tension(&w));
    // Legs of (4.5 - 0.5) / 2 = 2 m: the sheave's top at 8 m, the centre 0.25 m below.
    assert!((y - 7.75).abs() < 0.02, "got {y}");
    assert!((rope.tension(&w) - 0.5 * weight).abs() < 0.02 * weight, "each leg carries half");
}

#[test]
fn stiff_rope_stretches_by_its_load() {
    // EA = 3000 N; 3 m of it under 25 kg (250 N at g = 10) stretches 0.25 m.
    let mut w = world();
    let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let b = load(&mut w, Pos::new(0.0, 7.0, 0.0));
    let ea = 3000.0;
    let rope = w.create_rope_joint(
        &RopeJointDef::new(ceiling, b).path(&[(Vec3::ZERO, false), (Vec3::ZERO, true)]).length(3.0).stiffness(ea).damping_ratio(1.0),
    );
    settle(&mut w, 600);
    let weight = w.body_mass(b) * gravity(&w);
    let stretch = 3.0 * weight / ea;
    let y = w.body_position(b).y as f32;
    println!("stretch = {}, expected {stretch}", 7.0 - y);
    assert!((7.0 - y - stretch).abs() < 0.01, "stretched {} for {stretch}", 7.0 - y);
    assert!((rope.tension(&w) - weight).abs() < 0.02 * weight);
}

#[test]
fn rope_between_two_dynamic_bodies_pulls_both() {
    // No gravity: two bodies drifting apart stop at the rope's length.
    let mut w = World::new(&WorldDef::default().gravity(Vec3::ZERO)).expect("world");
    let a = load(&mut w, Pos::new(0.0, 0.0, 0.0));
    let b = load(&mut w, Pos::new(1.0, 0.0, 0.0));
    w.set_body_linear_velocity(a, Vec3::new(-1.0, 0.0, 0.0));
    w.set_body_linear_velocity(b, Vec3::new(1.0, 0.0, 0.0));
    let rope = w.create_rope_joint(&RopeJointDef::new(a, b).path(&[(Vec3::ZERO, false), (Vec3::ZERO, true)]).length(2.0));
    settle(&mut w, 120);
    let d = (w.body_position(b) - w.body_position(a)).length() as f32;
    assert!(d <= 2.02, "held within the length, got {d}");
    let p = w.body_linear_velocity(a) + w.body_linear_velocity(b);
    assert!(p.length() < 1e-3, "momentum stays zero");
    assert!(rope.tension(&w) >= 0.0);
}

/// A crane hook (10 kg) hung on a hoist rope, a 25 kg crate slung under it by
/// one sling from eye to eye through the hook's seat, `friction` at the seat.
/// The hook is kicked sideways; returns how much rope still runs through the
/// seat (the legs' length difference, max - min over the last second) and the
/// slip energy the seat took over the run.
fn kicked_sling(friction: f32) -> (f32, f32) {
    let mut w = world();
    let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let hook = w.create_body(&BodyDef::dynamic(Pos::new(0.0, 7.9, 0.0)));
    w.create_box_shape(hook, &ShapeDef::default().density(1250.0), Vec3::splat(0.1));
    let crate_ = load(&mut w, Pos::new(0.0, 6.582, 0.0));
    w.create_rope_joint(&RopeJointDef::new(ceiling, hook).path(&[(Vec3::ZERO, false), (Vec3::new(0.0, 0.1, 0.0), true)]).length(2.0));
    let path = [(Vec3::new(-0.25, 0.25, 0.0), false), (Vec3::new(0.0, -0.1, 0.0), true), (Vec3::new(0.25, 0.25, 0.0), false)];
    let sling = w.create_rope_joint(&RopeJointDef::new(crate_, hook).path(&path).length(2.0).friction(1, friction));
    w.set_body_linear_velocity(hook, Vec3::new(1.0, 0.0, 0.5));

    let mut slipped = 0.0;
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    let mut points = Vec::new();
    for step in 0..600 {
        w.step(DT, SUBSTEPS);
        slipped += sling.slip_energies(&w)[1];
        if step >= 540 {
            sling.world_points(&w, &mut points);
            let legs = ((points[1] - points[0]).length() - (points[2] - points[1]).length()) as f32;
            lo = lo.min(legs);
            hi = hi.max(legs);
        }
        // Capstan: one leg holds at most e^(friction * wrap) times the other, the
        // wrap under pi here.
        let tensions = sling.segment_tensions(&w);
        let bound = (friction * std::f32::consts::PI).exp() * 1.01;
        assert!(tensions[0] <= bound * tensions[1] + 1.0 && tensions[1] <= bound * tensions[0] + 1.0, "{tensions:?}");
    }
    (hi - lo, slipped)
}

#[test]
fn sling_slides_freely_without_friction() {
    let (sliding, slipped) = kicked_sling(0.0);
    println!("frictionless sling: legs vary {sliding} m");
    assert!(sliding > 0.02, "the hook keeps riding the sling, legs vary {sliding} m");
    assert_eq!(slipped, 0.0);
}

#[test]
fn friction_at_the_hook_stops_the_sling_sliding() {
    let (sliding, slipped) = kicked_sling(0.3);
    println!("sling at 0.3: legs vary {sliding} m, slip energy {slipped} J");
    assert!(sliding < 0.002, "the hook settles on the sling, legs vary {sliding} m");
    // Out of the kick's 6.25 J; the rest swings the whole rig.
    assert!(slipped > 0.1 && slipped < 6.25, "friction took {slipped} J");
}

#[test]
fn capstan_holds_unequal_legs() {
    // A crate slung from a fixed hook with its centre off to one side of the
    // eyes: without friction it slides until the legs pull alike; with enough
    // friction the legs hold different tensions instead.
    let tensions = |friction: f32| {
        let mut w = world();
        let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
        let b = load(&mut w, Pos::new(0.0, 8.5, 0.0));
        let path = [(Vec3::new(-0.25, 0.25, 0.0), true), (Vec3::ZERO, false), (Vec3::new(0.25, 0.25, 0.0), true)];
        // Taut as placed: two 1.27 m legs.
        let length = 2.0 * (0.25f32 * 0.25 + 1.25 * 1.25).sqrt();
        let rope = w.create_rope_joint(&RopeJointDef::new(ceiling, b).path(&path).length(length).friction(1, friction));
        // Push the crate's end down on one side: a 5 kg weight hung off the right eye.
        let weight = w.create_body(&BodyDef::dynamic(Pos::new(0.25, 8.0, 0.0)));
        w.create_box_shape(weight, &ShapeDef::default().density(200.0 * 0.2), Vec3::splat(0.25));
        w.create_rope_joint(
            &RopeJointDef::new(b, weight).path(&[(Vec3::new(0.25, 0.0, 0.0), false), (Vec3::new(0.0, 0.25, 0.0), true)]).length(0.25),
        );
        settle(&mut w, 600);
        let t = rope.segment_tensions(&w);
        (t, w.body_rotation(b))
    };
    let (free, _) = tensions(0.0);
    println!("frictionless legs {free:?}");
    assert!((free[0] - free[1]).abs() < 0.02 * free[0], "one tension without friction");
    let (held, q) = tensions(1.5);
    println!("legs at 1.5 {held:?}, crate {q:?}");
    assert!(held[1] > 1.1 * held[0], "the loaded leg pulls harder: {held:?}");
}

/// A 25 kg load hung 3 m under a sheave (the rope's end 2 m along the
/// ceiling), kicked sideways at 2 m/s, out of the sheave's plane. Returns the
/// most it swings out (m) over the first second and over the 10th.
fn kicked_hook(bend_damping: f32) -> (f32, f32) {
    let mut w = world();
    let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let b = load(&mut w, Pos::new(0.0, 7.0, 0.0));
    let path = [(Vec3::new(-2.0, 0.0, 0.0), false), (Vec3::ZERO, false), (Vec3::ZERO, true)];
    w.create_rope_joint(&RopeJointDef::new(ceiling, b).path(&path).length(5.0).bend_damping(bend_damping));
    w.set_body_linear_velocity(b, Vec3::new(0.0, 0.0, 2.0));
    let mut first = 0.0f32;
    let mut tenth = 0.0f32;
    for step in 0..600 {
        w.step(DT, SUBSTEPS);
        let out = (w.body_position(b).z as f32).abs();
        match step {
            0..60 => first = first.max(out),
            540.. => tenth = tenth.max(out),
            _ => {}
        }
    }
    (first, tenth)
}

#[test]
fn bending_damping_stills_a_swinging_hook() {
    let (first, tenth) = kicked_hook(0.0);
    println!("free: {first} m, then {tenth} m");
    assert!(first > 0.5 && tenth > 0.9 * first, "a frictionless rope swings on: {first} then {tenth}");

    // 400 N m² s on 3 m: 133 N m s against the swing's 225 kg m², about 0.3/s.
    let (first, tenth) = kicked_hook(400.0);
    println!("damped: {first} m, then {tenth} m");
    assert!(first > 0.4, "the kick still swings it: {first}");
    assert!(tenth < 0.15 * first, "the swing dies down: {first} then {tenth}");
}

/// Swing angle a steady side force holds a 25 kg load at, 3 m under a fixed
/// point, with the rope's bending stiffness `ei`.
fn side_pushed(ei: f32) -> f32 {
    let mut w = world();
    let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let b = load(&mut w, Pos::new(0.0, 7.0, 0.0));
    w.create_rope_joint(
        &RopeJointDef::new(ceiling, b)
            .path(&[(Vec3::ZERO, false), (Vec3::ZERO, true)])
            .length(3.0)
            .bend_stiffness(ei)
            .bend_damping(600.0),
    );
    for _ in 0..900 {
        w.apply_force_to_center(b, Vec3::new(0.4 * w.body_mass(b) * gravity(&w), 0.0, 0.0), true);
        w.step(DT, SUBSTEPS);
    }
    let p = w.body_position(b);
    (p.x as f32).atan2(10.0 - p.y as f32)
}

#[test]
fn bending_stiffness_straightens_the_rope() {
    // Free: tan(angle) = side / weight = 0.4.
    let free = side_pushed(0.0);
    println!("free angle {free}");
    assert!((free - 0.4f32.atan()).abs() < 0.01, "got {free}");

    // EI 1125 on 3 m: 375 N m per radian at the ceiling. About the ceiling,
    // 0.4 W L cos(a) = W L sin(a) + 375 a, with W L = 750 N m: a = 0.26.
    // (The load turns freely to the rope: its end takes no moment once still.)
    let stiff = side_pushed(1125.0);
    println!("stiff angle {stiff}");
    assert!((stiff - 0.2597).abs() < 0.01, "got {stiff}");
}

/// A stiff rope pulled aside rests where it was created: its rest
/// directions are the segment's direction then, in each end body's frame.
/// Made again mid-swing (a loaded world), a rope takes its directions at
/// creation as rest unless given its predecessor's
/// (`set_rest_directions`); given them, it swings on as the original does.
#[test]
fn a_rope_made_again_takes_its_predecessors_rest() {
    let make = |w: &mut World, ceiling: BodyId, b: BodyId| {
        w.create_rope_joint(
            &RopeJointDef::new(ceiling, b)
                .path(&[(Vec3::ZERO, false), (Vec3::ZERO, true)])
                .length(3.0)
                .bend_stiffness(1125.0)
                .bend_damping(50.0),
        )
    };
    let mut w = world();
    let ceiling = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let b = load(&mut w, Pos::new(0.0, 7.0, 0.0));
    let rope = make(&mut w, ceiling, b);
    let rest = rope.rest_directions(&w);
    assert!((rest[0][0] - Vec3::NEG_Y).length() < 1e-5 && (rest[0][1] - Vec3::NEG_Y).length() < 1e-5, "straight down: {rest:?}");
    assert_eq!(rest[1], [Vec3::ZERO; 2], "one segment");

    // Kicked: mid-swing after 20 steps.
    w.set_body_linear_velocity(b, Vec3::new(3.0, 0.0, 0.0));
    settle(&mut w, 20);
    let (p, q, v, av) = (w.body_position(b), w.body_rotation(b), w.body_linear_velocity(b), w.body_angular_velocity(b));
    assert!((p.x as f32) > 0.3, "swung out: {p:?}");

    // The same state, the rope made again: once with the original's rest,
    // once without.
    let again = |rest: Option<[[Vec3; 2]; MAX_ROPE_POINTS]>| {
        let mut w2 = world();
        let ceiling = w2.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
        let b2 = w2.create_body(&BodyDef::dynamic(p).rotation(q));
        w2.create_box_shape(b2, &ShapeDef::default().density(200.0), Vec3::splat(0.25));
        w2.set_body_linear_velocity(b2, v);
        w2.set_body_angular_velocity(b2, av);
        let rope2 = make(&mut w2, ceiling, b2);
        assert!((rope2.rest_directions(&w2)[0][0] - Vec3::NEG_Y).length() > 0.05, "made askew: its directions now");
        if let Some(rest) = rest {
            for (i, [s, e]) in rest.iter().enumerate() {
                rope2.set_rest_directions(&mut w2, i, *s, *e);
            }
            assert_eq!(rope2.rest_directions(&w2), rest);
        }
        settle(&mut w2, 120);
        w2.body_position(b2)
    };
    settle(&mut w, 120);
    let original = w.body_position(b);
    let kept = again(Some(rest));
    let askew = again(None);
    let off = |a: Pos| ((a.x - original.x) as f32).hypot((a.y - original.y) as f32);
    println!("original {original:?}, with the rest {kept:?} ({}), askew {askew:?} ({})", off(kept), off(askew));
    assert!(off(kept) < 0.01, "swings on as the original: {}", off(kept));
    assert!(off(askew) > 10.0 * off(kept).max(1e-3), "a rope resting askew swings elsewhere: {}", off(askew));
}

// ---------------------------------------------------------------------------
// Ropes over more than two bodies

/// Mechanical energy (J) of `bodies`: kinetic, rotational and gravitational.
fn energy(w: &World, bodies: &[BodyId]) -> f64 {
    let g = gravity(w) as f64;
    bodies
        .iter()
        .map(|&b| {
            let m = w.body_mass_data(b);
            let v = w.body_linear_velocity(b);
            let omega = w.body_rotation(b).inverse() * w.body_angular_velocity(b);
            let kinetic = 0.5 * m.mass * v.length_squared() + 0.5 * omega.dot(m.rotational_inertia * omega);
            kinetic as f64 + m.mass as f64 * g * w.body_world_center(b).y as f64
        })
        .sum()
}

fn kinetic(w: &World, bodies: &[BodyId]) -> f64 {
    bodies
        .iter()
        .map(|&b| {
            let m = w.body_mass_data(b);
            let v = w.body_linear_velocity(b);
            let omega = w.body_rotation(b).inverse() * w.body_angular_velocity(b);
            (0.5 * m.mass * v.length_squared() + 0.5 * omega.dot(m.rotational_inertia * omega)) as f64
        })
        .sum()
}

/// A box body of `mass` kg with half extents `half` at `p`.
fn body_of(w: &mut World, p: Pos, half: Vec3, mass: f32) -> BodyId {
    let b = w.create_body(&BodyDef::dynamic(p));
    let volume = 8.0 * half.x * half.y * half.z;
    w.create_box_shape(b, &ShapeDef::default().density(mass / volume), half);
    b
}

/// What one gating run measured over its 10 s.
#[derive(Debug)]
struct Held {
    /// Most the path measured over its length.
    worst_stretch: f32,
    /// Mechanical energy right after the kick, and the most it reached after.
    energy_start: f64,
    energy_peak: f64,
    /// Kinetic energy right after the kick, and its peak over the last second.
    kinetic_start: f64,
    kinetic_last_second: f64,
}

impl Held {
    fn check(&self, what: &str) {
        println!("{what}: {self:?}");
        assert!(self.worst_stretch <= 1.01, "{what}: the path stretched to {} of its length", self.worst_stretch);
        // The kick's energy is the scale: none of it may be made up.
        let scale = self.kinetic_start.max(1.0);
        assert!(
            self.energy_peak <= self.energy_start + 0.02 * scale,
            "{what}: energy grew from {} to {} J",
            self.energy_start,
            self.energy_peak
        );
        assert!(self.kinetic_last_second <= self.kinetic_start, "{what}: kinetic energy rose");
    }
}

/// Steps `w` 600 times (10 s) from a kick, measuring the rope and the bodies.
fn hold(w: &mut World, rope: RopeJointId, bodies: &[BodyId]) -> Held {
    let length = rope.length(w);
    let energy_start = energy(w, bodies);
    let kinetic_start = kinetic(w, bodies);
    let mut held =
        Held { worst_stretch: 0.0, energy_start, energy_peak: energy_start, kinetic_start, kinetic_last_second: 0.0 };
    for step in 0..600 {
        w.step(DT, SUBSTEPS);
        held.worst_stretch = held.worst_stretch.max(rope.current_length(w) / length);
        held.energy_peak = held.energy_peak.max(energy(w, bodies));
        if step >= 540 {
            held.kinetic_last_second = held.kinetic_last_second.max(kinetic(w, bodies));
        }
    }
    held
}

#[test]
fn a_light_body_between_heavy_ones_holds_its_length() {
    // A line made fast at a bollard (static), turned over a 60 kg cask's two
    // chimes (0.4 each), made fast under a 2 t crane hook hung 4 m under its
    // jib. The line is 3 % short as laid, so it hauls the hook over and
    // presses the cask down on the quay; the hook is then kicked sideways.
    let mut w = world();
    let quay = w.create_body(&BodyDef::fixed(Pos::new(0.0, -0.5, 0.0)));
    w.create_box_shape(quay, &ShapeDef::default(), Vec3::new(20.0, 0.5, 20.0));
    let bollard = w.create_body(&BodyDef::fixed(Pos::new(-4.0, 0.5, 0.0)));
    let jib = w.create_body(&BodyDef::fixed(Pos::new(4.0, 8.0, 0.0)));
    let cask = body_of(&mut w, Pos::new(0.0, 0.45, 0.0), Vec3::new(0.3, 0.45, 0.3), 60.0);
    let hook = body_of(&mut w, Pos::new(4.0, 4.0, 0.0), Vec3::splat(0.3), 2000.0);
    w.create_rope_joint(
        &RopeJointDef::new(jib, hook).path(&[(Vec3::ZERO, false), (Vec3::new(0.0, 0.3, 0.0), true)]).length(3.7),
    );

    let path = [
        (Vec3::ZERO, 0),
        (Vec3::new(-0.3, 0.45, 0.0), 1),
        (Vec3::new(0.3, 0.45, 0.0), 1),
        (Vec3::new(0.0, -0.3, 0.0), 2),
    ];
    let def =
        RopeJointDef::default().on_bodies(&[bollard, cask, hook]).path_on(&path).friction(1, 0.4).friction(2, 0.4);
    let line = w.create_rope_joint(&def.length(100.0));
    let laid = line.current_length(&w);
    line.set_length(&mut w, 0.97 * laid);
    settle(&mut w, 120);
    assert_eq!(line.bodies(&w), [Some(bollard), Some(cask), Some(hook), None]);
    let tension = line.tension(&w);
    println!("line laid {laid} m, hauled to {} m, tension {tension} N", line.length(&w));
    assert!(tension > 1000.0, "the line carries the hook over: {tension} N");

    w.set_body_linear_velocity(hook, Vec3::new(0.0, 0.0, 1.0));
    hold(&mut w, line, &[cask, hook]).check("cask on chimes");
}

#[test]
fn a_light_hook_between_a_trolley_and_its_load_holds_its_length() {
    // Gantry crane: a 5 t trolley runs along x under a static gantry. The
    // hoist rope leaves the gantry's winch, runs over the trolley's sheave,
    // down round a 40 kg hook block's two sheaves (0.25 each) and back up to
    // the trolley's dead end. A 2 t load hangs 1.5 m under the hook on a
    // sling; it is kicked sideways along the gantry and across it.
    let mut w = world();
    let gantry = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let trolley = body_of(&mut w, Pos::new(0.0, 9.5, 0.0), Vec3::new(0.5, 0.25, 0.5), 5000.0);
    let rail = PrismaticJointDef::new(gantry, trolley)
        .anchors(Vec3::new(0.0, -0.5, 0.0), Vec3::ZERO)
        .enable_limit(true)
        .translation_range(-1.0, 1.0);
    w.create_prismatic_joint(&rail);
    let hook = body_of(&mut w, Pos::new(0.0, 6.0, 0.0), Vec3::new(0.25, 0.1, 0.1), 40.0);
    let load = body_of(&mut w, Pos::new(0.0, 4.2, 0.0), Vec3::splat(0.3), 2000.0);
    let sling =
        RopeJointDef::new(hook, load).path(&[(Vec3::new(0.0, -0.1, 0.0), false), (Vec3::new(0.0, 0.3, 0.0), true)]);
    w.create_rope_joint(&sling.length(1.4));

    let path = [
        (Vec3::new(-0.3, 0.0, 0.0), 0),
        (Vec3::new(-0.3, -0.25, 0.0), 1),
        (Vec3::new(-0.2, 0.1, 0.0), 2),
        (Vec3::new(0.2, 0.1, 0.0), 2),
        (Vec3::new(0.3, -0.25, 0.0), 1),
    ];
    let def = RopeJointDef::default()
        .on_bodies(&[gantry, trolley, hook])
        .path_on(&path)
        .friction(1, 0.1)
        .friction(2, 0.25)
        .friction(3, 0.25);
    let hoist = w.create_rope_joint(&def.length(100.0));
    let laid = hoist.current_length(&w);
    hoist.set_length(&mut w, laid);
    settle(&mut w, 120);
    let tension = hoist.tension(&w);
    let weight = (w.body_mass(hook) + w.body_mass(load)) * gravity(&w);
    println!("hoist {laid} m, tension {tension} N of {weight} N on two falls");
    assert!((tension - 0.5 * weight).abs() < 0.1 * weight, "two falls carry hook and load");

    w.set_body_linear_velocity(load, Vec3::new(1.0, 0.0, 1.0));
    hold(&mut w, hoist, &[trolley, hook, load]).check("crane hook");
}

fn joint_total(w: &World) -> i32 {
    // SAFETY: a live world's id.
    unsafe { sys::b3World_GetCounters(w.raw()) }.jointCount
}

#[test]
fn three_body_block_and_tackle() {
    // The rope's end on a fixed boom, down under a 50 kg block's sheave, back
    // up over the boom's sheave and down to a 25 kg load: one tension, the
    // load's weight; the block hangs on two falls, 2T.
    let mut w = world();
    let boom = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let block = body_of(&mut w, Pos::new(-0.5, 8.0, 0.0), Vec3::splat(0.2), 50.0);
    let load = body_of(&mut w, Pos::new(1.0, 7.0, 0.0), Vec3::splat(0.25), 25.0);
    let path = [
        (Vec3::new(-0.7, 0.0, 0.0), 0),
        (Vec3::new(-0.2, 0.2, 0.0), 1),
        (Vec3::new(0.2, 0.2, 0.0), 1),
        (Vec3::new(-0.3, 0.0, 0.0), 0),
        (Vec3::new(1.0, 0.0, 0.0), 0),
        (Vec3::new(0.0, 0.25, 0.0), 2),
    ];
    let rope =
        w.create_rope_joint(&RopeJointDef::default().on_bodies(&[boom, block, load]).path_on(&path).length(100.0));
    let laid = rope.current_length(&w);
    rope.set_length(&mut w, laid);
    settle(&mut w, 300);
    let t = rope.segment_tensions(&w);
    let weight = 25.0 * gravity(&w);
    println!("tackle tensions {:?}, block {:?}, load {:?}", &t[..5], w.body_position(block), w.body_position(load));
    for (i, &ti) in t[..5].iter().enumerate() {
        assert!((ti - weight).abs() < 0.02 * weight, "segment {i} pulls {ti} N, not the load's {weight}");
    }
    assert!(w.body_linear_velocity(block).length() < 0.01 && w.body_linear_velocity(load).length() < 0.01, "at rest");
    // The block's two falls hold its 50 kg.
    let falls = t[0] + t[2];
    assert!((falls - 50.0 * gravity(&w)).abs() < 0.03 * falls);
    assert_eq!(rope.bodies(&w), [Some(boom), Some(block), Some(load), None]);
    assert_eq!(&rope.point_bodies(&w)[..6], &[0, 1, 1, 0, 0, 2]);
}

#[test]
fn a_rope_between_fixed_bodies_puts_a_moving_one_first() {
    // A ring slides on a line stretched between two posts: the ring (slot 2
    // in the def) is the rope's first body, the points follow it.
    let mut w = world();
    let left = w.create_body(&BodyDef::fixed(Pos::new(-2.0, 5.0, 0.0)));
    let right = w.create_body(&BodyDef::fixed(Pos::new(2.0, 5.0, 0.0)));
    let ring = body_of(&mut w, Pos::new(-1.0, 4.0, 0.0), Vec3::splat(0.1), 5.0);
    // Damped, so it comes to rest instead of swinging along the line.
    w.set_body_linear_damping(ring, 2.0);
    let path = [(Vec3::ZERO, 0), (Vec3::ZERO, 2), (Vec3::ZERO, 1)];
    let rope = w.create_rope_joint(&RopeJointDef::default().on_bodies(&[left, right, ring]).path_on(&path).length(5.0));
    assert_eq!(rope.bodies(&w), [Some(ring), Some(right), Some(left), None]);
    assert_eq!(&rope.point_bodies(&w)[..3], &[2, 0, 1]);
    settle(&mut w, 300);
    let p = w.body_position(ring);
    println!("ring at {p:?}");
    // Frictionless: it slides to the middle, 1.5 m under the posts.
    assert!((p.x as f32).abs() < 0.1 && (p.y as f32 - 3.5).abs() < 0.01, "{p:?}");
}

#[test]
fn capstan_on_a_third_body_holds_unequal_legs() {
    // A 25 kg and a 40 kg load hung either side of a fixed post: frictionless,
    // the heavier runs down; at 0.3 (e^(0.3 pi) = 2.6 > 1.6) the post holds them.
    let run = |friction: f32| {
        let mut w = world();
        let post = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
        let light = body_of(&mut w, Pos::new(-0.5, 8.0, 0.0), Vec3::splat(0.25), 25.0);
        let heavy = body_of(&mut w, Pos::new(0.5, 8.0, 0.0), Vec3::splat(0.25), 40.0);
        let path = [
            (Vec3::new(0.0, 0.25, 0.0), 0),
            (Vec3::new(-0.5, 0.0, 0.0), 2),
            (Vec3::new(0.5, 0.0, 0.0), 2),
            (Vec3::new(0.0, 0.25, 0.0), 1),
        ];
        let def = RopeJointDef::default()
            .on_bodies(&[light, heavy, post])
            .path_on(&path)
            .friction(1, friction)
            .friction(2, friction);
        let rope = w.create_rope_joint(&def.length(100.0));
        let laid = rope.current_length(&w);
        rope.set_length(&mut w, laid);
        settle(&mut w, 120);
        (w.body_position(heavy).y as f32, rope.segment_tensions(&w))
    };
    let (free_y, _) = run(0.0);
    let (held_y, t) = run(0.3);
    println!("heavy at {free_y} free, {held_y} held; legs {:?}", &t[..3]);
    assert!(free_y < 7.0, "frictionless, the heavy load runs down: {free_y}");
    assert!((held_y - 8.0).abs() < 0.05, "the post holds: {held_y}");
    assert!(t[2] > 1.4 * t[0], "the legs pull unlike: {:?}", &t[..3]);
}

/// A 4-body rope: a 25 kg end load and two 50 kg blocks hung in its bights
/// under a fixed beam, one tension through it all.
fn four_body_rig(w: &mut World) -> (RopeJointId, BodyId, [BodyId; 3]) {
    let beam = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
    let b1 = body_of(w, Pos::new(0.0, 8.0, 0.0), Vec3::splat(0.2), 50.0);
    let b2 = body_of(w, Pos::new(2.0, 8.0, 0.0), Vec3::splat(0.2), 50.0);
    let b3 = body_of(w, Pos::new(4.0, 8.0, 0.0), Vec3::splat(0.2), 25.0);
    let path = [
        (Vec3::new(-0.2, 0.0, 0.0), 0),
        (Vec3::new(-0.2, 0.2, 0.0), 1),
        (Vec3::new(0.2, 0.2, 0.0), 1),
        (Vec3::new(0.2, 0.0, 0.0), 0),
        (Vec3::new(1.8, 0.0, 0.0), 0),
        (Vec3::new(-0.2, 0.2, 0.0), 2),
        (Vec3::new(0.2, 0.2, 0.0), 2),
        (Vec3::new(2.2, 0.0, 0.0), 0),
        (Vec3::new(4.0, 0.0, 0.0), 0),
        (Vec3::new(0.0, 0.2, 0.0), 3),
    ];
    let mut def = RopeJointDef::default().on_bodies(&[beam, b1, b2, b3]).path_on(&path);
    for i in 1..path.len() - 1 {
        def = def.friction(i, 0.2);
    }
    let rope = w.create_rope_joint(&def.length(100.0));
    let laid = rope.current_length(w);
    rope.set_length(w, laid);
    (rope, beam, [b1, b2, b3])
}

#[test]
fn four_body_rope_sleeps_and_wakes_as_one() {
    let mut w = world();
    let (rope, _, loads) = four_body_rig(&mut w);
    // Set it running: the end load drops, the blocks rise, until the sheaves' friction stops them.
    w.set_body_linear_velocity(loads[2], Vec3::new(0.0, -1.0, 0.0));
    let mut steps = 0;
    while loads.iter().any(|&b| w.is_body_awake(b)) {
        w.step(DT, SUBSTEPS);
        steps += 1;
        assert!(steps < 1200, "the rig never slept");
        // One island: all asleep or none.
        let awake = loads.iter().filter(|&&b| w.is_body_awake(b)).count();
        assert!(awake == 0 || awake == 3, "{awake} of 3 awake");
    }
    let t = rope.segment_tensions(&w);
    println!("slept after {steps} steps, tensions {:?}", &t[..9]);
    let weight = 25.0 * gravity(&w);
    assert!((t[8] - weight).abs() < 0.02 * weight, "the end load hangs on its segment: {}", t[8]);

    w.set_body_awake(loads[2], true);
    assert!(loads.iter().all(|&b| w.is_body_awake(b)), "waking one wakes the rope's bodies");
    w.step(DT, SUBSTEPS);
    assert!(loads.iter().all(|&b| w.is_body_awake(b)));
}

#[test]
fn body_joints_report_the_rope_from_every_body() {
    let mut w = world();
    let (rope, beam, loads) = four_body_rig(&mut w);
    for b in [beam, loads[0], loads[1], loads[2]] {
        let mut joints = Vec::new();
        w.body_joints(b, &mut joints);
        assert_eq!(w.body_joint_count(b), 1);
        assert_eq!(joints, vec![rope.joint()], "body {b:?} reports the rope once");
        assert_eq!(w.joint_type(joints[0]), JointType::Rope);
    }
}

#[test]
fn destroying_a_middle_body_destroys_the_rope_and_its_links() {
    let mut w = world();
    let base = joint_total(&w);
    let (rope, beam, loads) = four_body_rig(&mut w);
    // The rope and a link for each of bodies 2 and 3.
    assert_eq!(joint_total(&w), base + 3);
    settle(&mut w, 30);
    w.destroy_body(loads[1]);
    assert!(!w.is_joint_valid(rope.joint()));
    assert_eq!(joint_total(&w), base);
    for b in [beam, loads[0], loads[2]] {
        assert_eq!(w.body_joint_count(b), 0);
    }
    settle(&mut w, 60);
    assert!(w.body_linear_velocity(loads[2]).y < -1.0, "the end load falls free");

    // Destroying the rope itself takes its links.
    let (rope, _, loads) = four_body_rig(&mut w);
    assert_eq!(joint_total(&w), base + 3);
    w.destroy_joint(rope, true);
    assert_eq!(joint_total(&w), base);
    assert!(loads.iter().all(|&b| w.body_joint_count(b) == 0));
    settle(&mut w, 10);
}

#[test]
fn coincident_points_take_no_grip() {
    // A 25 kg and a 30 kg load either side of a sheave at 0.3. Given as one
    // point it wraps pi and holds them (e^(0.3 pi) = 2.6 > 1.2). Given as two
    // coincident points, the zero-length segment between them has no
    // direction: neither point wraps, and the heavier load runs down as
    // without friction (it used to read as 90 degrees at each, which held).
    let run = |points: &[(Vec3, u8)], friction: f32| {
        let mut w = world();
        let beam = w.create_body(&BodyDef::fixed(Pos::new(0.0, 10.0, 0.0)));
        let light = body_of(&mut w, Pos::new(-0.5, 8.0, 0.0), Vec3::splat(0.25), 25.0);
        let heavy = body_of(&mut w, Pos::new(0.5, 8.0, 0.0), Vec3::splat(0.25), 30.0);
        let mut def = RopeJointDef::default().on_bodies(&[light, heavy, beam]).path_on(points);
        for i in 1..points.len() - 1 {
            def = def.friction(i, friction);
        }
        let rope = w.create_rope_joint(&def.length(100.0));
        let laid = rope.current_length(&w);
        rope.set_length(&mut w, laid);
        settle(&mut w, 60);
        (w.body_position(heavy).y as f32, rope.segment_tensions(&w))
    };
    let (end_l, end_h) = ((Vec3::new(0.0, 0.25, 0.0), 0), (Vec3::new(0.0, 0.25, 0.0), 1));
    let (free, _) = run(&[end_l, (Vec3::ZERO, 2), (Vec3::ZERO, 2), end_h], 0.0);
    let (one, _) = run(&[end_l, (Vec3::ZERO, 2), end_h], 0.3);
    let (two, t) = run(&[end_l, (Vec3::ZERO, 2), (Vec3::ZERO, 2), end_h], 0.3);
    println!("heavy at {free} frictionless, {one} on one point, {two} on two coincident; legs {:?}", &t[..3]);
    assert!(one > free + 0.3, "one point grips: {one}, frictionless {free}");
    assert!((two - free).abs() < 0.001, "coincident points take no grip: {two}, frictionless {free}");
    assert!((t[0] - t[2]).abs() < 0.01 * t[0], "one tension: {:?}", &t[..3]);
}
