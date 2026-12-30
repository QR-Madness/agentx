import type { ComponentProps, MouseEvent } from 'react';
import { cn } from '../../lib/utils';

/**
 * The name of a row that takes a click, as the button by which the keyboard opens it. Its click goes on
 * to the row, whose handler does the work. The mouse uses the row as before: a press on the name does not
 * focus it, but takes the focus from where it was, since a box that is being edited saves when it loses
 * it. The ring is drawn around the row, which has to be `position: relative`.
 */
function pressLikeTheRow(e: MouseEvent<HTMLButtonElement>) {
  e.preventDefault();
  const around = e.currentTarget.parentElement?.closest<HTMLElement>('[tabindex]');
  if (around) around.focus({ preventScroll: true });
  else (document.activeElement as HTMLElement | null)?.blur();
}

export function RowOpen({ className, ...props }: ComponentProps<'button'>) {
  return <button type="button" onMouseDown={pressLikeTheRow} {...props} className={cn('row-open', className)} />;
}
