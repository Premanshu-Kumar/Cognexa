// How many questions this person can still ask, in words. The admin has no limit.
export function describeLimit(limit) {
  if (!limit) return "";
  const { left, of, shared, message } = limit;
  if (message) return message;
  if (shared) return `${left} ${left === 1 ? "question" : "questions"} left for everyone together.`;
  return `${left} of ${of} ${of === 1 ? "question" : "questions"} left.`;
}

// Next to the question field, the number only matters when few are left
export const isLow = (limit) => Boolean(limit) && limit.left <= 3;
