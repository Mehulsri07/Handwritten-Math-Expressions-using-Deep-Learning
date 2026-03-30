

class MathSolverError(Exception):
    pass


class MathSolver:

    def __init__(self, expression: str):
        self.raw = expression
        self.text = self._normalize(expression)
        self.pos = 0

    @staticmethod
    def _normalize(expr: str) -> str:
        expr = expr.replace('÷', '/').replace('×', '*').replace('x', '*')
        expr = expr.strip().rstrip('=').strip()
        expr = expr.replace(' ', '')
        return expr

    def solve(self) -> float:
        if not self.text:
            raise MathSolverError("Empty expression")
        try:
            result = self._expr()
            if self.pos < len(self.text):
                raise MathSolverError(
                    f"Unexpected character at position {self.pos}: '{self.text[self.pos]}'"
                )
            return result
        except (ZeroDivisionError,):
            raise MathSolverError("Division by zero")
        except MathSolverError:
            raise
        except Exception as e:
            raise MathSolverError(f"Parse error: {e}")

    def _peek(self) -> str | None:
        if self.pos < len(self.text):
            return self.text[self.pos]
        return None

    def _consume(self, expected: str = None) -> str:
        ch = self._peek()
        if expected and ch != expected:
            raise MathSolverError(
                f"Expected '{expected}' at position {self.pos}, got '{ch}'"
            )
        self.pos += 1
        return ch

    def _expr(self) -> float:
        result = self._term()
        while self._peek() in ('+', '-'):
            op = self._consume()
            right = self._term()
            if op == '+':
                result += right
            else:
                result -= right
        return result

    def _term(self) -> float:
        result = self._factor()
        while self._peek() in ('*', '/'):
            op = self._consume()
            right = self._factor()
            if op == '*':
                result *= right
            else:
                if right == 0:
                    raise MathSolverError("Division by zero")
                result /= right
        return result

    def _factor(self) -> float:
        if self._peek() == '-':
            self._consume()
            return -self._atom()
        return self._atom()

    def _atom(self) -> float:
        if self._peek() == '(':
            self._consume('(')
            result = self._expr()
            self._consume(')')
            return result
        return self._number()

    def _number(self) -> float:
        start = self.pos
        while self._peek() is not None and (self._peek().isdigit() or self._peek() == '.'):
            self.pos += 1
        if self.pos == start:
            ch = self._peek() or 'EOF'
            raise MathSolverError(f"Expected number at position {start}, got '{ch}'")
        token = self.text[start:self.pos]
        try:
            return float(token)
        except ValueError:
            raise MathSolverError(f"Invalid number: '{token}'")


def solve_expression(expression: str) -> str:
    try:
        solver = MathSolver(expression)
        result = solver.solve()
        if result == int(result):
            return str(int(result))
        else:
            return f"{result:.4g}"
    except MathSolverError as e:
        return f"Error: {e}"


if __name__ == "__main__":
    tests = [
        ("3 + 4", "7"),
        ("6 * 2", "12"),
        ("9 ÷ 3", "3"),
        ("(8 - 5)", "3"),
        ("5 + 4 * 2", "13"),
        ("3 * (7 - 2)", "15"),
        ("0.5 + 0.3", "0.8"),
        ("2.7 - 1.4", "1.3"),
        ("(10 + 5) * 2 - 6", "24"),
        ("100 - (25 + 15) * 2", "20"),
        ("50 / (5 + 5) * 4", "20"),
        ("125 / (5 * 5)", "5"),
    ]
    print("Math Solver Tests:")
    print("-" * 50)
    for expr, expected in tests:
        result = solve_expression(expr)
        status = "✅" if result == expected else "❌"
        print(f"  {status}  {expr:30s} → {result:>8s}  (expected {expected})")
