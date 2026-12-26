/**
 * What a notice card shows: the application's title, then its text when it has one, so two
 * notices with the same text stay apart.
 */

export function noticeLines(item: { title: string; detail?: string | null }): string[] {
  return item.detail ? [item.title, item.detail] : [item.title]
}

/** The links a notice may carry, as the server checks them: https, or a path on the application's site. */
const LINK =
  /^(?:https:\/\/(?:[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|\[[0-9A-Fa-f:.]+\])(?::[0-9]{1,5})?(?:[/?#]|$)|\/(?!\/))(?:[A-Za-z0-9\-._~!$&'()*+,;=:@/?#]|%[0-9A-Fa-f]{2})*$/

/**
 * Where a notice's link leads when clicked, else null and it is shown as text. Checked again
 * here, right where it is clicked. A path leads where the host's `sitePage` says it does.
 */
export function noticeLink(
  link: string | null | undefined,
  sitePage?: (path: string) => string | null,
): string | null {
  if (!link || !LINK.test(link)) return null
  return link.startsWith("/") ? (sitePage?.(link) ?? null) : link
}

/** A notice's named values as text; an amount with its currency, exactly as recorded. */
export function noticeFields(
  fields: { name: string; value: string; currency?: string | null }[] | undefined,
): [name: string, value: string][] {
  return (fields ?? []).map((field) => [
    field.name,
    field.currency ? `${field.value} ${field.currency}` : field.value,
  ])
}
