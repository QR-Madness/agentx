/** Calendar days between then and now: 0 is today, also just after midnight. */
export function daysAgo(then: Date, now = new Date()): number {
  const day = (d: Date) => Date.UTC(d.getFullYear(), d.getMonth(), d.getDate());
  return Math.max(0, Math.round((day(now) - day(then)) / 86_400_000));
}

/**
 * When something was said: "6:28 PM" today, "Yesterday, 6:28 PM", else "Nov 3". That is
 * enough in a list; a message, `withTime`, also says the time then: "Nov 3, 6:28 PM".
 */
export function whenSaid(
  then: Date | string | null | undefined,
  { withTime = false, now = new Date() }: { withTime?: boolean; now?: Date } = {},
): string {
  const date = then ? new Date(then) : null;
  if (!date || Number.isNaN(date.getTime())) return '';
  const days = daysAgo(date, now);
  const time = date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  if (days === 0) return time;
  if (days === 1) return `Yesterday, ${time}`;
  const day = date.toLocaleDateString([], {
    month: 'short', day: 'numeric', ...(date.getFullYear() !== now.getFullYear() && { year: 'numeric' }),
  });
  return withTime ? `${day}, ${time}` : day;
}
