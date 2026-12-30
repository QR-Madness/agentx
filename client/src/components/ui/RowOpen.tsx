import type { ComponentProps } from 'react';
import { cn } from '../../lib/utils';

/**
 * The name of a row that takes a click, as the button by which the keyboard opens it. Its click goes on
 * to the row, whose handler does the work. The mouse uses the row as before: a press on the name leaves
 * the focus where it was. The ring is drawn around the row, which has to be `position: relative`.
 */
export function RowOpen({ className, ...props }: ComponentProps<'button'>) {
  return <button type="button" onMouseDown={(e) => e.preventDefault()} {...props} className={cn('row-open', className)} />;
}
