"""Demonstrations for `splineax._operators._tagged`.

The reference for correctness is the dense Jacobian from `jax.jacfwd`. A
`lineax.JacobianLinearOperator` of a function and a `lineax.FunctionLinearOperator` of
its JVP must give the same `BCOO`, in indices and values, when they share a tag.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental.sparse import BCOO, BCSR

from splineax._operators._bcoo import BCOOLinearOperator
from splineax._operators._bcsr import BCSRLinearOperator
from splineax._operators._coloring import JacobianDirection
from splineax._operators._sparsity_detection import create_sparsity_coloring_tag
from splineax._operators._sparsity_pattern_tags import (
    ContentSparsityPatternTag,
    select_sparsity_pattern_tag,
)
from splineax._operators._sparsity_patterns import create_sparsity_pattern_tag
from splineax._operators._tagged import materialise_as_bcoo

from .conftest import SQUARE_MATRIX


def elementwise_function(point: jax.Array, args: object) -> jax.Array:
    """An elementwise map, whose Jacobian is diagonal."""
    del args
    return jnp.sin(point) + point**2


def banded_function(point: jax.Array, args: object) -> jax.Array:
    """A nearest-neighbor coupling, whose rectangular Jacobian is banded and needs more
    than one color."""
    del args
    return jnp.diff(point) * point[:-1] + jnp.cos(point[1:])


def shifted_function(point: jax.Array, args: object) -> jax.Array:
    """A diagonal term plus a cyclic shift, whose Jacobian has two nonzeros per row."""
    del args
    return 4.0 * point + jnp.roll(point, 1)


EVALUATION_POINT = jnp.linspace(1.0, 2.0, 6)


def dense_jacobian(function, point: jax.Array) -> jax.Array:
    """Return the dense Jacobian of `function` at `point`."""
    return jax.jacfwd(lambda input_point: function(input_point, None))(point)


def jvp_operator(function, point: jax.Array, tag: object) -> lx.FunctionLinearOperator:
    """A `lineax.FunctionLinearOperator` of the JVP of `function` at `point`."""

    def jvp_of_function(tangent: jax.Array) -> jax.Array:
        _, output_tangent = jax.jvp(
            lambda input_point: function(input_point, None), (point,), (tangent,)
        )
        return output_tangent

    return lx.FunctionLinearOperator(
        jvp_of_function, jax.ShapeDtypeStruct(point.shape, point.dtype), tags=tag
    )


class TestConversion:
    """A tagged operator converts to a sparse matrix.

    The sparse matrix equals the dense Jacobian or the dense matrix of the operator.
    """

    def test_sparse_operators_are_returned_or_converted(
        self,
    ) -> None:
        """A sparse operator is returned or converted to a `BCOO` operator.

        `materialise_as_bcoo` returns the same object for a `BCOOLinearOperator`. It
        converts a `BCSRLinearOperator` to a `BCOOLinearOperator` with the same matrix.
        """
        dense = dense_jacobian(banded_function, EVALUATION_POINT)
        bcoo_operator = BCOOLinearOperator(BCOO.fromdense(dense))
        assert materialise_as_bcoo(bcoo_operator) is bcoo_operator
        bcsr_operator = BCSRLinearOperator(BCSR.fromdense(dense))
        converted = materialise_as_bcoo(bcsr_operator)
        assert isinstance(converted, BCOOLinearOperator)
        np.testing.assert_allclose(converted.as_matrix(), dense)

    @pytest.mark.parametrize("function", [elementwise_function, banded_function])
    def test_jacobian_operator_matches_the_dense_jacobian(self, function) -> None:
        """A tagged Jacobian operator materializes to the dense Jacobian.

        `materialise_as_bcoo` converts a `lineax.JacobianLinearOperator` that has a
        coloring tag to a `BCOOLinearOperator`. Its dense matrix equals the dense
        Jacobian from `jax.jacfwd`. The tag is in the tags of the result. The test uses
        an elementwise function and a banded function.
        """
        tag = create_sparsity_coloring_tag(function, EVALUATION_POINT)
        operator = lx.JacobianLinearOperator(function, EVALUATION_POINT, tags=tag)
        materialized = materialise_as_bcoo(operator)
        assert isinstance(materialized, BCOOLinearOperator)
        np.testing.assert_allclose(
            materialized.as_matrix(), dense_jacobian(function, EVALUATION_POINT)
        )
        assert tag in materialized.tags

    @pytest.mark.parametrize("function", [elementwise_function, banded_function])
    @pytest.mark.parametrize("jac", ["fwd", "bwd"])
    def test_function_operator_of_a_jvp_matches_the_jacobian_operator(
        self, function, jac: JacobianDirection
    ) -> None:
        """A JVP operator and a Jacobian operator give the same matrix.

        The first operator is a `lineax.FunctionLinearOperator` of `jax.jvp` of a
        function. The second is a `lineax.JacobianLinearOperator` of the same function.
        With a shared tag, their `BCOO` matrices have the same indices and values, and
        the indices equal the indices of the tag. The test covers both directions of the
        Jacobian.
        """
        tag = create_sparsity_coloring_tag(function, EVALUATION_POINT, jac=jac)
        jacobian = materialise_as_bcoo(
            lx.JacobianLinearOperator(function, EVALUATION_POINT, tags=tag)
        ).matrix
        function_matrix = materialise_as_bcoo(
            jvp_operator(function, EVALUATION_POINT, tag)
        ).matrix
        np.testing.assert_array_equal(jacobian.indices, function_matrix.indices)
        np.testing.assert_allclose(jacobian.data, function_matrix.data, rtol=1e-6)
        np.testing.assert_array_equal(jacobian.indices, tag.indices)

    def test_custom_vjp_function_converts_with_bwd(
        self,
    ) -> None:
        """A function with only a custom VJP converts in the backward direction.

        A function that defines a custom VJP and no JVP rule materializes with `jac` set
        to `"bwd"`. The dense matrix equals the diagonal Jacobian of the function.
        """

        @jax.custom_vjp
        def scale(point: jax.Array) -> jax.Array:
            return 2.0 * point

        def scale_forward(point: jax.Array) -> tuple[jax.Array, None]:
            return scale(point), None

        def scale_backward(residual: None, cotangent: jax.Array) -> tuple[jax.Array]:
            del residual
            return (2.0 * cotangent,)

        scale.defvjp(scale_forward, scale_backward)

        def function(point: jax.Array, args: object) -> jax.Array:
            del args
            return scale(point) * point

        tag = create_sparsity_pattern_tag(BCOO.fromdense(jnp.eye(4)))
        operator = lx.JacobianLinearOperator(
            function, jnp.arange(1.0, 5.0), tags=tag, jac="bwd"
        )
        np.testing.assert_allclose(
            materialise_as_bcoo(operator).as_matrix(),
            jnp.diag(4.0 * jnp.arange(1.0, 5.0)),
        )

    def test_pytree_inputs_and_outputs_are_raveled(
        self,
    ) -> None:
        """Pytree inputs and outputs are raveled.

        A function with a dictionary input and a tuple output materializes to a matrix
        with four rows and four columns. The rows and the columns follow the order of
        the leaves.
        """

        def function(
            point: dict[str, jax.Array], args: object
        ) -> tuple[jax.Array, ...]:
            del args
            return point["a"] * point["b"], jnp.sin(point["a"])

        point = {"a": jnp.array([1.0, 2.0]), "b": jnp.array([3.0, 4.0])}
        tag = create_sparsity_coloring_tag(function, point)
        operator = lx.JacobianLinearOperator(function, point, tags=tag)
        expected = jnp.array(
            [
                [3.0, 0.0, 1.0, 0.0],
                [0.0, 4.0, 0.0, 2.0],
                [jnp.cos(1.0), 0.0, 0.0, 0.0],
                [0.0, jnp.cos(2.0), 0.0, 0.0],
            ]
        )
        np.testing.assert_allclose(materialise_as_bcoo(operator).as_matrix(), expected)

    def test_tagged_linear_operator_adds_its_tags(
        self,
    ) -> None:
        """A `lineax.TaggedLinearOperator` adds its tag to the result.

        The wrapped `lineax.JacobianLinearOperator` has no tag, and the
        `lineax.TaggedLinearOperator` has the coloring tag. `materialise_as_bcoo`
        materializes the dense Jacobian and the tag is in the tags of the result.
        """
        tag = create_sparsity_coloring_tag(banded_function, EVALUATION_POINT)
        inner = lx.JacobianLinearOperator(banded_function, EVALUATION_POINT)
        operator = lx.TaggedLinearOperator(inner, tag)
        materialized = materialise_as_bcoo(operator)
        assert tag in materialized.tags
        np.testing.assert_allclose(
            materialized.as_matrix(), dense_jacobian(banded_function, EVALUATION_POINT)
        )

    def test_tagged_sparse_operator_adds_the_tags(self) -> None:
        """A `lineax.TaggedLinearOperator` adds its tags to a sparse operator.

        `materialise_as_bcoo` converts a `lineax.TaggedLinearOperator` around a
        `BCOOLinearOperator` to a `BCOOLinearOperator`. The result has
        `lineax.symmetric_tag` and the dense matrix of the wrapped operator.
        """
        tagged = lx.TaggedLinearOperator(
            BCOOLinearOperator(BCOO.fromdense(SQUARE_MATRIX)), lx.symmetric_tag
        )
        result = materialise_as_bcoo(tagged)
        assert lx.symmetric_tag in result.tags
        np.testing.assert_allclose(result.as_matrix(), SQUARE_MATRIX)

    def test_unsorted_tag_sets_the_entry_order(
        self,
    ) -> None:
        """The entries of a `BCOO` follow the order of the tag.

        A tag with unsorted diagonal indices gives a materialized `BCOO` with the
        indices in the same order. The values at these entries are the derivatives of
        the function at the entries.
        """
        indices = np.array([[2, 2], [0, 0], [1, 1], [3, 3]])
        pattern = BCOO((jnp.ones(4), jnp.asarray(indices)), shape=(4, 4))
        tag = create_sparsity_pattern_tag(pattern)
        point = jnp.arange(1.0, 5.0)
        operator = lx.JacobianLinearOperator(elementwise_function, point, tags=tag)
        matrix = materialise_as_bcoo(operator).matrix
        np.testing.assert_array_equal(matrix.indices, indices)
        np.testing.assert_allclose(
            matrix.data, (jnp.cos(point) + 2 * point)[indices[:, 0]]
        )

    @pytest.mark.parametrize("jac", ["fwd", "bwd"])
    def test_transposes_materialize_to_the_transposed_matrix(
        self,
        jac: JacobianDirection,
    ) -> None:
        """A transposed tagged operator materializes to the transposed matrix.

        The transpose carries the transposed tag, and its entries keep the same order.
        The test checks a `lineax.JacobianLinearOperator` and a
        `lineax.FunctionLinearOperator`, in both directions. The indices and values
        equal those of the transpose of the forward matrix.
        """
        tag = create_sparsity_coloring_tag(banded_function, EVALUATION_POINT, jac=jac)
        for operator in (
            lx.JacobianLinearOperator(banded_function, EVALUATION_POINT, tags=tag),
            jvp_operator(banded_function, EVALUATION_POINT, tag),
        ):
            forward = materialise_as_bcoo(operator).matrix
            transposed = materialise_as_bcoo(operator.transpose()).matrix
            assert isinstance(transposed, BCOO)
            np.testing.assert_array_equal(transposed.indices, forward.T.indices)
            np.testing.assert_allclose(transposed.data, forward.T.data, rtol=1e-6)


class TestColoringDirection:
    """The coloring direction depends on the operator and the tag.

    A plain tag colors in the direction of the operator. A coloring in the tag takes
    precedence.
    """

    @pytest.mark.parametrize(("jac", "mode"), [("fwd", "fwd"), ("bwd", "rev")])
    def test_plain_tag_colors_in_the_operator_direction(
        self, jac: JacobianDirection, mode: str
    ) -> None:
        """A plain tag is colored in the direction of the operator.

        A tag without a coloring takes its direction from the `jac` argument of the
        operator. The operator materializes to the dense Jacobian. Afterwards the tag
        has a cached coloring with the mode `"fwd"` for `"fwd"` and `"rev"` for `"bwd"`.
        """
        tag = create_sparsity_pattern_tag(
            BCOO.fromdense(dense_jacobian(banded_function, EVALUATION_POINT))
        )
        assert isinstance(tag, ContentSparsityPatternTag)
        operator = lx.JacobianLinearOperator(
            banded_function, EVALUATION_POINT, tags=tag, jac=jac
        )
        materialized = materialise_as_bcoo(operator)
        np.testing.assert_allclose(
            materialized.as_matrix(), dense_jacobian(banded_function, EVALUATION_POINT)
        )
        assert tag.get_jacobian_coloring(jac).mode == mode

    def test_tag_coloring_wins_over_the_operator_direction(
        self,
    ) -> None:
        """The coloring of a tag takes precedence over the operator direction.

        A tag with a forward coloring is used by an operator that requests the direction
        `"bwd"`. The tag does not compute a coloring for the direction `"bwd"`. The
        indices of the materialized matrix equal the indices of the tag.
        """
        tag = create_sparsity_coloring_tag(banded_function, EVALUATION_POINT, jac="fwd")
        operator = lx.JacobianLinearOperator(
            banded_function, EVALUATION_POINT, tags=tag, jac="bwd"
        )
        materialized = materialise_as_bcoo(operator)
        assert "bwd" not in tag._colorings
        np.testing.assert_array_equal(materialized.matrix.indices, tag.indices)


class TestOperatorBehavior:
    """A tagged operator keeps its tag and its values under JAX.

    The operator works with `jax.jit` and `lineax.linearise`, and its tags answer the
    property predicates.
    """

    def test_jit_cache_is_stable_across_points(
        self,
    ) -> None:
        """Operators with a shared tag compile once.

        Two `lineax.JacobianLinearOperator` objects that share a tag at different points
        call the same `eqx.filter_jit` function. The function traces once and returns
        the data of the dense Jacobian at each point.
        """
        tag = create_sparsity_coloring_tag(banded_function, EVALUATION_POINT)
        trace_log: list[bool] = []

        @eqx.filter_jit
        def materialize_data(operator: lx.AbstractLinearOperator) -> jax.Array:
            trace_log.append(True)
            return materialise_as_bcoo(operator).matrix.data

        for shift in (0.0, 1.0):
            point = EVALUATION_POINT + shift
            operator = lx.JacobianLinearOperator(banded_function, point, tags=tag)
            expected = BCOO.fromdense(dense_jacobian(banded_function, point)).data
            np.testing.assert_allclose(materialize_data(operator), expected, rtol=1e-6)
        assert len(trace_log) == 1

    def test_linearized_operator_keeps_its_tag(
        self,
    ) -> None:
        """Linearization keeps the tag of a tagged operator.

        `lineax.linearise` of a tagged `lineax.JacobianLinearOperator` returns a
        `lineax.FunctionLinearOperator` that has the same tag. The result materializes
        to the same matrix as the Jacobian.
        """
        tag = create_sparsity_coloring_tag(banded_function, EVALUATION_POINT)
        operator = lx.JacobianLinearOperator(
            banded_function, EVALUATION_POINT, tags=tag
        )
        linearized = lx.linearise(operator)
        assert isinstance(linearized, lx.FunctionLinearOperator)
        assert select_sparsity_pattern_tag(linearized.tags) == tag
        np.testing.assert_allclose(
            materialise_as_bcoo(linearized).as_matrix(),
            dense_jacobian(banded_function, EVALUATION_POINT),
            rtol=1e-6,
        )

    def test_mv_matches_the_dense_jacobian(
        self,
    ) -> None:
        """The matrix-vector product matches the dense Jacobian.

        The `mv` method of a tagged `lineax.JacobianLinearOperator` returns the product
        of the dense Jacobian and a vector.
        """
        tag = create_sparsity_coloring_tag(banded_function, EVALUATION_POINT)
        operator = lx.JacobianLinearOperator(
            banded_function, EVALUATION_POINT, tags=tag
        )
        vector = jnp.arange(1.0, 7.0)
        expected = dense_jacobian(banded_function, EVALUATION_POINT) @ vector
        np.testing.assert_allclose(operator.mv(vector), expected, rtol=1e-6)

    def test_tags_drive_property_predicates(
        self,
    ) -> None:
        """Tags reach the Lineax structural predicates.

        An untagged `lineax.JacobianLinearOperator` reports `False` for
        `lineax.is_symmetric` and `lineax.is_diagonal`. With `lineax.symmetric_tag`,
        `lineax.is_symmetric` is `True` and the operator is its own transpose. With
        `lineax.diagonal_tag`, `lineax.is_diagonal` is `True`.
        """
        plain = lx.JacobianLinearOperator(elementwise_function, EVALUATION_POINT)
        assert lx.is_symmetric(plain) is False
        assert lx.is_diagonal(plain) is False

        symmetric = lx.JacobianLinearOperator(
            elementwise_function, EVALUATION_POINT, tags=lx.symmetric_tag
        )
        assert lx.is_symmetric(symmetric) is True
        # A symmetric operator transposes to itself.
        assert symmetric.transpose() is symmetric

        diagonal = lx.JacobianLinearOperator(
            elementwise_function, EVALUATION_POINT, tags=lx.diagonal_tag
        )
        assert lx.is_diagonal(diagonal) is True


class TestConservativePatterns:
    """A tag pattern has to contain each entry of the Jacobian.

    An entry outside the pattern is lost, and an entry in the pattern that is zero in the
    Jacobian does no harm.
    """

    def test_entry_outside_the_pattern_gives_an_incorrect_matrix(self) -> None:
        """A Jacobian entry outside the pattern changes another entry.

        The tag has a diagonal pattern, so one color contains all columns. The Jacobian
        also has a shifted entry in each row, and `materialise_as_bcoo` adds it to the
        diagonal entry of the row. The result is five times the identity matrix.
        """
        point = jnp.ones(5)
        tag = create_sparsity_pattern_tag(BCOO.fromdense(jnp.eye(5)))
        operator = lx.JacobianLinearOperator(shifted_function, point, tags=tag)
        matrix = materialise_as_bcoo(operator).matrix.todense()
        np.testing.assert_allclose(matrix, 5.0 * np.eye(5))

    def test_pattern_with_extra_entries_gives_the_correct_matrix(self) -> None:
        """A pattern with extra entries gives the Jacobian.

        The tag has all 25 entries of a 5 by 5 matrix. The extra entries of the result
        are zeros, and the dense matrix equals the Jacobian from `jax.jacfwd`.
        """
        point = jnp.ones(5)
        tag = create_sparsity_pattern_tag(BCOO.fromdense(jnp.ones((5, 5))))
        operator = lx.JacobianLinearOperator(shifted_function, point, tags=tag)
        matrix = materialise_as_bcoo(operator).matrix
        assert matrix.nse == 25
        expected = jax.jacfwd(shifted_function)(point, None)
        np.testing.assert_allclose(matrix.todense(), expected)


class TestRejectedInputs:
    """Invalid operators raise an error.

    The conversion rejects an operator without a usable tag and an operator with a wrong
    shape or dtype.
    """

    def test_missing_tag_is_rejected(
        self,
    ) -> None:
        """An operator without a tag is rejected.

        `materialise_as_bcoo` raises a `TypeError` for a `lineax.JacobianLinearOperator`
        without a tag. The message says that the operator needs a sparsity-pattern tag.
        """
        operator = lx.JacobianLinearOperator(banded_function, EVALUATION_POINT)
        with pytest.raises(TypeError, match="needs a sparsity-pattern tag"):
            materialise_as_bcoo(operator)

    def test_identity_tag_is_rejected(
        self,
    ) -> None:
        """A tag without concrete indices is rejected.

        `materialise_as_bcoo` raises a `TypeError` for an operator that has an identity
        tag. The message says that the tag has no concrete indices.
        """
        operator = lx.JacobianLinearOperator(
            banded_function, EVALUATION_POINT, tags=create_sparsity_pattern_tag()
        )
        with pytest.raises(TypeError, match="without concrete indices"):
            materialise_as_bcoo(operator)

    def test_shape_mismatch_is_rejected(
        self,
    ) -> None:
        """A tag and an operator with different shapes are rejected.

        `materialise_as_bcoo` raises a `ValueError` if the tag and the operator have
        different shapes. The test uses the tag of an elementwise function with a banded
        function that has a rectangular Jacobian.
        """
        tag = create_sparsity_coloring_tag(elementwise_function, EVALUATION_POINT)
        operator = lx.JacobianLinearOperator(
            banded_function, EVALUATION_POINT, tags=tag
        )
        with pytest.raises(ValueError, match="has shape"):
            materialise_as_bcoo(operator)

    def test_complex_dtype_is_rejected(
        self,
    ) -> None:
        """An operator with a complex dtype is rejected.

        `materialise_as_bcoo` raises a `TypeError` for a `lineax.JacobianLinearOperator`
        that has a complex input. The message says that only real dtypes are supported.
        """
        tag = create_sparsity_pattern_tag(BCOO.fromdense(jnp.eye(2)))
        operator = lx.JacobianLinearOperator(
            elementwise_function, jnp.ones(2, dtype=jnp.complex64), tags=tag
        )
        with pytest.raises(TypeError, match="only supports real dtypes"):
            materialise_as_bcoo(operator)

    def test_unsupported_operator_is_rejected(
        self,
    ) -> None:
        """An unsupported operator is rejected.

        `materialise_as_bcoo` raises a `TypeError` for a `lineax.MatrixLinearOperator`.
        """
        with pytest.raises(TypeError, match="requires a"):
            materialise_as_bcoo(lx.MatrixLinearOperator(jnp.eye(2)))
