/**
 * What a notice card shows: the application's title, then its text when it has one, so two
 * notices with the same text stay apart.
 */

export function noticeLines(item: { title: string; detail?: string | null }): string[] {
  return item.detail ? [item.title, item.detail] : [item.title]
}
