//! Product placement and publication service for nested builder scopes.
//!
//! Mirrors upstream `build123d/build_common.py::_PublicationService`, adapted to
//! explicit [`BuildScope`] ownership and [`Builder`] trait dispatch.

use b123d_core::enums::{Mode, ShapeType};
use b123d_core::geometry::{Location, Plane};
use b123d_core::Result;
use b123d_topology::shape_core::make_compound_from_shapes;
use b123d_topology::Shape;

use crate::common::builder::Builder;
use crate::common::scope::BuildScope;
use crate::common::types::{BuilderMeta, BuilderTag};

/// Places completed local products according to scope placements / workplanes
/// and publishes them once into a parent [`Builder`], honoring [`Mode`].
pub struct PublicationService;

impl PublicationService {
    /// Return the combined placement frames (`publication * output`) where a
    /// scope's product is placed in its parent's coordinate frame.
    ///
    /// Mirrors upstream `_PublicationService.placements`.
    #[inline]
    pub fn placements(scope: &BuildScope) -> Vec<Location> {
        scope.placements()
    }

    /// Return the combined placement frames prefixed by `workplane.location()`
    /// (`workplane * publication * output`).
    ///
    /// When `workplane` equals `Plane::xy()`, this returns the same locations
    /// as [`Self::placements`].
    pub fn placements_in_workplane(scope: &BuildScope, workplane: Plane) -> Vec<Location> {
        let base = scope.placements();
        let wp_loc = workplane.location();
        if wp_loc == Location::identity() {
            return base;
        }
        base.into_iter().map(|loc| wp_loc * loc).collect()
    }

    /// Derive a child [`BuildScope`] capturing publication locations from
    /// `parent` while keeping the child's own construction stacks isolated.
    ///
    /// When `include_workplane` is `true`, the child's publication locations
    /// capture `parent.effective_locations()` (`active_workplanes ×
    /// active_locations`); otherwise they capture `parent.active_locations()`.
    pub fn child_scope(
        parent: &BuildScope,
        output_placements: Vec<Location>,
        include_workplane: bool,
    ) -> BuildScope {
        let pub_locs = if include_workplane {
            parent.effective_locations()
        } else {
            parent.active_locations().to_vec()
        };
        BuildScope::child_for_publication(pub_locs, output_placements)
    }

    /// Shallow topology copy preserving metadata without cloning unrelated
    /// builder state (mirrors upstream `_PublicationService._topology_copy`).
    #[inline]
    pub fn topology_copy(product: &Shape) -> Shape {
        product.clone()
    }

    /// Place `product` at an explicit slice of `placements`.
    ///
    /// - Empty `product` is returned unchanged.
    /// - An empty slice or `[Location::identity()]` returns a clone.
    /// - A single non-identity placement moves `product` once.
    /// - Multiple placements are collected into a `Compound` carrying the
    ///   original shape metadata (`label`, `material`, `color`).
    pub fn place_at(product: &Shape, placements: &[Location]) -> Result<Shape> {
        if product.is_empty() {
            return Ok(product.clone());
        }
        if placements.is_empty() || (placements.len() == 1 && placements[0] == Location::identity())
        {
            return Ok(product.clone());
        }
        if placements.len() == 1 {
            return product.moved(placements[0]);
        }

        let source = Self::topology_copy(product);
        let mut placed = Vec::with_capacity(placements.len());
        for &loc in placements {
            placed.push(source.moved(loc)?);
        }
        let mut compound = make_compound_from_shapes(&placed)?;
        compound.with_meta_from(product);
        Ok(compound)
    }

    /// Apply every `publication × output` placement in `scope` to `product`.
    ///
    /// Mirrors upstream `_PublicationService.place`. The optional `result_type`
    /// hint mirrors upstream's distinction between concrete topologies (e.g.
    /// `Shell`) and compound wrappers (`Part`, `Sketch`, `Curve`): multi-copy
    /// placements are always collected into a `Compound` shape carrying the
    /// source's metadata.
    pub fn place(
        product: &Shape,
        scope: &BuildScope,
        _result_type: Option<ShapeType>,
    ) -> Result<Shape> {
        let placements = Self::placements(scope);
        Self::place_at(product, &placements)
    }

    /// Apply `meta` (`label`, `material`, `color`) onto a copy of `product`
    /// and place it according to `scope`.
    pub fn place_with_meta(
        product: &Shape,
        scope: &BuildScope,
        meta: &BuilderMeta,
    ) -> Result<Shape> {
        let mut local = Self::topology_copy(product);
        meta.apply_to_shape(&mut local);
        Self::place(&local, scope, None)
    }

    /// Place `product` using `scope` and dispatch it once into `target`,
    /// honoring `mode` ([`Mode::Private`] returns the placed shape without
    /// mutating `target`).
    ///
    /// Mirrors upstream `_PublicationService.publish(..., place=True)`.
    pub fn publish<B: Builder + ?Sized>(
        product: &Shape,
        scope: &BuildScope,
        mode: Mode,
        target: &mut B,
        source_tag: Option<BuilderTag>,
    ) -> Result<Shape> {
        let placements = Self::placements(scope);
        let placed = Self::place_at(product, &placements)?;
        Self::publish_placed(placed, mode, target, source_tag, &placements)
    }

    /// Place `product` in `workplane` (`workplane × publication × output`) and
    /// dispatch it once into `target`, honoring `mode`.
    pub fn publish_on_workplane<B: Builder + ?Sized>(
        product: &Shape,
        scope: &BuildScope,
        workplane: Plane,
        mode: Mode,
        target: &mut B,
        source_tag: Option<BuilderTag>,
    ) -> Result<Shape> {
        let placements = Self::placements_in_workplane(scope, workplane);
        let placed = Self::place_at(product, &placements)?;
        Self::publish_placed(placed, mode, target, source_tag, &placements)
    }

    /// Dispatch an already-placed `product` once into `target`, honoring
    /// `mode` ([`Mode::Private`] skips target integration).
    ///
    /// Mirrors upstream `_PublicationService.publish(..., place=False)`.
    pub fn publish_placed<B: Builder + ?Sized>(
        product: Shape,
        mode: Mode,
        target: &mut B,
        source_tag: Option<BuilderTag>,
        placements: &[Location],
    ) -> Result<Shape> {
        if mode == Mode::Private || product.is_empty() {
            return Ok(product);
        }
        target.accept_publication(product.clone(), source_tag, mode, placements)?;
        Ok(product)
    }

    /// Place `child`'s local product (with `child.meta()` applied) and publish
    /// it into `parent` using `child.meta().mode`.
    pub fn publish_builder<Child: Builder + ?Sized, Parent: Builder + ?Sized>(
        child: &Child,
        parent: &mut Parent,
    ) -> Result<Shape> {
        Self::publish_builder_with_mode(child, parent, child.meta().mode)
    }

    /// Place `child`'s local product (with `child.meta()` applied) and publish
    /// it into `parent` using an explicit `mode` override.
    pub fn publish_builder_with_mode<Child: Builder + ?Sized, Parent: Builder + ?Sized>(
        child: &Child,
        parent: &mut Parent,
        mode: Mode,
    ) -> Result<Shape> {
        let mut local = Self::topology_copy(child.active_shape());
        child.meta().apply_to_shape(&mut local);
        Self::publish(&local, child.scope(), mode, parent, Some(child.tag()))
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::{Color, Vector};
    use b123d_topology::Solid;

    use crate::common::types::BuildPart;

    fn make_unit_box() -> Shape {
        Shape::from(Solid::make_box(2.0, 2.0, 2.0).unwrap())
    }

    #[test]
    fn placements_combine_publication_output_and_workplane() {
        let mut parent = BuildScope::new();
        parent.push_workplane(Plane::xy().offset(10.0));
        parent.push_locations(vec![
            Location::from_position((1.0, 0.0, 0.0)),
            Location::from_position((2.0, 0.0, 0.0)),
        ]);

        let child = PublicationService::child_scope(
            &parent,
            vec![Location::from_position((0.0, 5.0, 0.0))],
            true,
        );
        let locs = PublicationService::placements(&child);
        assert_eq!(locs.len(), 2);
        assert!(locs[0]
            .position
            .approx_eq(Vector::new(1.0, 5.0, 10.0), 1e-9));
        assert!(locs[1]
            .position
            .approx_eq(Vector::new(2.0, 5.0, 10.0), 1e-9));

        let no_wp = PublicationService::child_scope(
            &parent,
            vec![Location::from_position((0.0, 5.0, 0.0))],
            false,
        );
        let wp_locs = PublicationService::placements_in_workplane(&no_wp, Plane::xy().offset(3.0));
        assert_eq!(wp_locs.len(), 2);
        assert!(wp_locs[0]
            .position
            .approx_eq(Vector::new(1.0, 5.0, 3.0), 1e-9));
    }

    #[test]
    fn place_multi_preserves_metadata_and_creates_compound() {
        let mut box_shape = make_unit_box();
        box_shape.label = "peg".to_owned();
        box_shape.color = Some(Color::from_rgba(1.0, 0.0, 0.0, 1.0));

        let scope = BuildScope::child_for_publication(
            vec![
                Location::from_position((0.0, 0.0, 0.0)),
                Location::from_position((10.0, 0.0, 0.0)),
            ],
            vec![Location::identity()],
        );
        let placed = PublicationService::place(&box_shape, &scope, None).unwrap();
        assert_eq!(placed.shape_type(), ShapeType::Compound);
        assert_eq!(placed.label, "peg");
        assert!(placed.color.is_some());
        let bb = placed.bounding_box().unwrap();
        assert!((bb.max().x - 12.0).abs() < 1e-6);
    }

    #[test]
    fn publish_honors_private_add_and_subtract_modes() {
        let mut parent = BuildPart::new();
        let box_shape = make_unit_box();

        // Mode::Add populates parent.
        let scope_base = BuildScope::new();
        PublicationService::publish(
            &box_shape,
            &scope_base,
            Mode::Add,
            &mut parent,
            Some(BuilderTag::BuildPart),
        )
        .unwrap();
        let vol_initial = parent.active_shape().volume();
        assert!((vol_initial - 8.0).abs() < 1e-5);

        // Mode::Private returns placed product without modifying parent.
        let scope_shifted = BuildScope::child_for_publication(
            vec![Location::from_position((10.0, 0.0, 0.0))],
            vec![Location::identity()],
        );
        let private_out = PublicationService::publish(
            &box_shape,
            &scope_shifted,
            Mode::Private,
            &mut parent,
            Some(BuilderTag::BuildPart),
        )
        .unwrap();
        assert!(!private_out.is_empty());
        assert!((parent.active_shape().volume() - 8.0).abs() < 1e-5);

        // Mode::Subtract cuts half the volume when shifted by (1, 0, 0).
        let scope_cut = BuildScope::child_for_publication(
            vec![Location::from_position((1.0, 0.0, 0.0))],
            vec![Location::identity()],
        );
        PublicationService::publish(
            &box_shape,
            &scope_cut,
            Mode::Subtract,
            &mut parent,
            Some(BuilderTag::BuildPart),
        )
        .unwrap();
        assert!((parent.active_shape().volume() - 4.0).abs() < 1e-5);
    }

    #[test]
    fn publish_builder_transfers_metadata_and_respects_mode() {
        let mut parent = BuildPart::new();
        let mut child =
            BuildPart::with_placements(vec![Location::from_position((5.0, 0.0, 0.0))], Mode::Add);
        child.meta_mut().label = "block".to_owned();
        child
            .add_to_context(&[make_unit_box()], true, true, Mode::Add)
            .unwrap();

        let published = PublicationService::publish_builder(&child, &mut parent).unwrap();
        assert_eq!(published.label, "block");
        let bb = parent.active_shape().bounding_box().unwrap();
        assert!((bb.min().x - 5.0).abs() < 1e-6);
        assert!((bb.max().x - 7.0).abs() < 1e-6);
    }
}
