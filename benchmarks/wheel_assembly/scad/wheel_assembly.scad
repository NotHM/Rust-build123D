// High-detail parametric Wheel + Tire + Tread + Spokes + Brake Rotor benchmark
// Coordinate frame: Axle = Z, mid-plane = z = 0, outward face = +Z, brake side = -Z
// Units: millimeters (220 mm nominal outer diameter)

DETAIL_FN = 72;
$fn = DETAIL_FN;

// ---------------------------------------------------------------------------
// 1. Rim Barrel (18-point revolved profile)
// ---------------------------------------------------------------------------
module rim_barrel() {
    profile = [
        [59.0, -43.0], [76.0, -43.0], [76.0, -39.5], [71.0, -39.0],
        [71.0, -29.0], [72.2, -27.5], [71.0, -25.5], [63.0, -18.0],
        [63.0,  16.0], [71.0,  24.0], [72.2,  26.5], [71.0,  28.5],
        [71.0,  39.0], [76.0,  39.5], [76.0,  43.0], [68.0,  43.0],
        [65.0,  38.0], [59.0,  35.0]
    ];
    rotate_extrude(convexity = 10)
        polygon(profile);
}

// ---------------------------------------------------------------------------
// 2. Spoke helper (connects p0 -> p1 with optional lightening groove)
// ---------------------------------------------------------------------------
module spoke_solid(base_deg, side) {
    a0 = base_deg + side * 4.0;
    a1 = base_deg + side * 16.5;
    p0 = [23.0 * cos(a0), 23.0 * sin(a0), 16.0];
    p1 = [61.5 * cos(a1), 61.5 * sin(a1), 29.5];
    d  = p1 - p0;
    L  = norm(d);
    mid = (p0 + p1) / 2;
    yaw   = atan2(d[1], d[0]);
    pitch = -atan2(d[2], sqrt(d[0]*d[0] + d[1]*d[1]));

    translate(mid)
        rotate([0, 0, yaw])
            rotate([0, pitch, 0])
                difference() {
                    cube([L + 4.0, 7.0, 10.5], center = true);
                    translate([0, 0, 4.2])
                        cube([L - 4.0, 2.8, 3.2], center = true);
                }
}

// ---------------------------------------------------------------------------
// 3. Rim + Hub + 5-Lug Bolts + 10 Y-Spokes + 20 Rivets + Valve Stem
// ---------------------------------------------------------------------------
module rim_assembly() {
    color([0.74, 0.77, 0.82])
    union() {
        difference() {
            union() {
                rim_barrel();

                // Center hub, front cone, center cap
                translate([0, 0, -16.0])
                    cylinder(h = 40.0, r = 27.0);
                translate([0, 0, 24.0])
                    cylinder(h = 6.0, r1 = 27.0, r2 = 22.0);
                translate([0, 0, 20.0])
                    cylinder(h = 11.5, r = 15.0);

                // 10 sculpted split Y-spokes
                for (i = [0 : 4]) {
                    base = i * 72.0 + 36.0;
                    spoke_solid(base, -1);
                    spoke_solid(base,  1);
                }

                // 20 perimeter beadlock bolts
                for (k = [0 : 19]) {
                    ang = k * 18.0;
                    rotate([0, 0, ang])
                        translate([71.8, 0, 41.5])
                            cylinder(h = 3.7, r = 1.8);
                }

                // Valve stem along +X at theta = 0, z = +26
                translate([46.0, 0, 26.0])
                    rotate([0, 90, 0])
                        cylinder(h = 17.0, r = 2.2);
            }

            // Axle bore
            translate([0, 0, -18.0])
                cylinder(h = 40.0, r = 11.0);

            // Center cap trim groove (annulus r_in=11.5, r_out=14.0, z=29.8..32.5)
            translate([0, 0, 29.8])
                difference() {
                    cylinder(h = 2.7, r = 14.0);
                    translate([0, 0, -1.0])
                        cylinder(h = 4.7, r = 11.5);
                }

            // 5 lug through-holes + front counterbores
            for (i = [0 : 4]) {
                rotate([0, 0, i * 72.0]) {
                    translate([20.5, 0, -18.0])
                        cylinder(h = 50.0, r = 3.0);
                    translate([20.5, 0, 12.0])
                        cylinder(h = 20.0, r = 5.4);
                }
            }

            // 5 rear weight-reduction pockets
            for (i = [0 : 4]) {
                rotate([0, 0, i * 72.0 + 36.0])
                    translate([19.5, 0, -17.5])
                        cylinder(h = 12.5, r = 4.5);
            }
        }

        // 5 hex-head lug bolts seated inside counterbores
        for (i = [0 : 4]) {
            rotate([0, 0, i * 72.0])
                translate([20.5, 0, 11.5])
                    cylinder(h = 12.5, r = 4.4, $fn = 6);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Cross-Drilled Slotted Brake Rotor
// ---------------------------------------------------------------------------
module brake_rotor() {
    color([0.52, 0.54, 0.58])
    difference() {
        union() {
            // Friction ring: r=29..54, z=-29..-23
            translate([0, 0, -29.0])
                difference() {
                    cylinder(h = 6.0, r = 54.0);
                    translate([0, 0, -1.0])
                        cylinder(h = 8.0, r = 29.0);
                }
            // Mounting hat: r=14..31, z=-29..-15.5
            translate([0, 0, -29.0])
                difference() {
                    cylinder(h = 13.5, r = 31.0);
                    translate([0, 0, -1.0])
                        cylinder(h = 15.5, r = 14.0);
                }
        }

        // 36 cross-drilled cooling holes (12 x 3)
        radii = [35.0, 41.5, 48.0];
        for (k = [0 : 11]) {
            for (j = [0 : 2]) {
                ang = k * 30.0 + j * 5.0;
                rotate([0, 0, ang])
                    translate([radii[j], 0, -31.0])
                        cylinder(h = 10.0, r = 2.0);
            }
        }

        // 12 radial brake slots
        for (k = [0 : 11]) {
            rotate([0, 0, k * 30.0 + 15.0])
                translate([41.5, 0, -23.0])
                    cube([16.0, 1.8, 2.4], center = true);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Pneumatic Tire Carcass + 3 Grooves + 48 Buttresses + 216 Tread Blocks
// ---------------------------------------------------------------------------
module tire_crown_envelope() {
    env = [
        [ 98.0, -42.5], [104.5, -42.5], [109.2, -34.0],
        [110.0,   0.0], [109.2,  34.0], [104.5,  42.5],
        [ 98.0,  42.5]
    ];
    rotate_extrude(convexity = 6)
        polygon(env);
}

module single_tread_pitch_raw() {
    // 2 left-shoulder split chevron blades
    for (s = [-1, 1]) {
        translate([107.25, s * 2.5, 30.6])
            rotate([24.0, 0, 0])
                cube([9.5, 3.4, 20.5], center = true);
    }
    // 2 right-shoulder split chevron blades (phase-shifted +5 deg)
    rotate([0, 0, 5.0])
        for (s = [-1, 1]) {
            translate([107.25, s * 2.5, -30.6])
                rotate([-24.0, 0, 0])
                    cube([9.5, 3.4, 20.5], center = true);
        }
    // 1 left-center rib block
    translate([107.25, 0, 8.7])
        rotate([18.0, 0, 0])
            cube([9.5, 6.8, 11.6], center = true);
    // 1 right-center rib block (phase-shifted +5 deg)
    rotate([0, 0, 5.0])
        translate([107.25, 0, -8.7])
            rotate([-18.0, 0, 0])
                cube([9.5, 6.8, 11.6], center = true);
}

module single_tread_pitch_crowned() {
    intersection() {
        single_tread_pitch_raw();
        tire_crown_envelope();
    }
}

module tire_assembly() {
    carcass = [
        [71.0, -38.5], [78.0, -43.5], [88.0, -46.0], [97.5, -45.5],
        [102.5, -42.5], [104.5, -38.0], [104.5, 38.0], [102.5, 42.5],
        [97.5, 45.5], [88.0, 46.0], [78.0, 43.5], [71.0, 38.5],
        [71.0, 31.0], [77.0, 34.0], [87.0, 36.5], [94.5, 35.0],
        [96.5, 28.0], [96.5, -28.0], [94.5, -35.0], [87.0, -36.5],
        [77.0, -34.0], [71.0, -31.0]
    ];

    color([0.14, 0.14, 0.15])
    union() {
        // Grooved carcass
        difference() {
            rotate_extrude(convexity = 10)
                polygon(carcass);
            for (zc = [-17.5, 0.0, 17.5]) {
                rotate_extrude(convexity = 4)
                    polygon([
                        [101.8, zc - 2.3], [113.0, zc - 2.3],
                        [113.0, zc + 2.3], [101.8, zc + 2.3]
                    ]);
            }
        }

        // 48 sidewall traction buttresses (24 per side)
        for (side = [-1, 1]) {
            for (k = [0 : 23]) {
                rotate([0, 0, k * 15.0])
                    translate([97.0, 0, side * 44.0])
                        cube([11.0, 4.5, 3.8], center = true);
            }
        }

        // 216 crowned directional split-sipe tread blocks (36 x 6)
        for (k = [0 : 35]) {
            rotate([0, 0, k * 10.0])
                single_tread_pitch_crowned();
        }
    }
}

module wheel_assembly() {
    rim_assembly();
    brake_rotor();
    tire_assembly();
}

wheel_assembly();
