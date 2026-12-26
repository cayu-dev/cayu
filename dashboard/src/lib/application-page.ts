/**
 * Where a path on the application's own site leads from this dashboard, or null when that
 * isn't certain. The server says only where its API is: on this origin the application is
 * here too, and on another one nothing says which site its pages are on.
 */
export function applicationPage(path: string, apiBaseUrl: string, origin: string): string | null {
  return new URL(apiBaseUrl, origin).origin === origin ? path : null
}
