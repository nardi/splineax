"""Contains `JaxprEnvironment`, the values that the variables in a jaxpr have during its
interpretation.

The handlers for the linear solves replace the variable values that contain the previous
solver state. Thus the environment is a class that the interpreter passes to them, and
not a local `dict` in the interpreter.
"""

from collections.abc import Mapping, Sequence

from jax.extend.core import Jaxpr, JaxprEqn, Literal, Var

from splineax.transform._equations import JaxprValue


class JaxprEnvironment:
    """The value that each variable in a jaxpr has, and the set of variables that depend
    on a tangent argument."""

    values: dict[Var, JaxprValue]
    """The value that the interpretation has written for each variable."""

    tangent_variables: set[Var]
    """The variables whose value depends on a tangent argument."""

    def __init__(
        self,
        jaxpr: Jaxpr,
        consts: Sequence[JaxprValue],
        args: Sequence[JaxprValue],
        tangent_args: Sequence[bool] = (),
    ) -> None:
        self.values = {}
        for constvar, constval in zip(jaxpr.constvars, consts):
            self.values[constvar] = constval
        for invar, arg in zip(jaxpr.invars, args):
            self.values[invar] = arg
        self.tangent_variables = {
            invar for invar, is_tangent in zip(jaxpr.invars, tangent_args) if is_tangent
        }

    def read(self, atom: Var | Literal) -> JaxprValue:
        """Return the value that a variable has or that a literal contains."""
        return atom.val if isinstance(atom, Literal) else self.values[atom]

    def read_tangent_flags(self, eqn: JaxprEqn) -> list[bool]:
        """Return for each operand in `eqn` whether it depends on a tangent argument."""
        return [
            not isinstance(atom, Literal) and atom in self.tangent_variables
            for atom in eqn.invars
        ]

    def write_outputs(
        self, eqn: JaxprEqn, outputs: Sequence[JaxprValue], depends_on_tangent: bool
    ) -> None:
        """Write the output values that `eqn` produces, and mark them as tangents if an
        operand depends on a tangent."""
        if depends_on_tangent:
            self.tangent_variables.update(eqn.outvars)
        for outvar, value in zip(eqn.outvars, outputs):
            self.values[outvar] = value

    def substitute_values(self, substitutions: Mapping[Var, JaxprValue]) -> None:
        """Replace the value that each variable in `substitutions` has."""
        self.values.update(substitutions)
