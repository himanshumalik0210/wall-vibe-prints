def unify(expression1, expression2):
	substitutions = {}

	def is_variable(term):
		return isinstance(term, str) and term.startswith("?")

	def resolve(term):
		while is_variable(term) and term in substitutions:
			term = substitutions[term]
		return term

	def occurs(variable, term):
		term = resolve(term)
		if variable == term:
			return True
		if isinstance(term, (tuple, list)):
			for part in term:
				if occurs(variable, part):
					return True
		return False

	def unify_terms(left, right):
		left = resolve(left)
		right = resolve(right)

		if left == right:
			return True

		if is_variable(left):
			if occurs(left, right):
				return False
			substitutions[left] = right
			return True

		if is_variable(right):
			if occurs(right, left):
				return False
			substitutions[right] = left
			return True

		if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
			if len(left) != len(right):
				return False
			for left_part, right_part in zip(left, right):
				if not unify_terms(left_part, right_part):
					return False
			return True

		return False

	if not unify_terms(expression1, expression2):
		return None

	result = {}
	for variable in substitutions:
		result[variable] = resolve(substitutions[variable])
	return result
