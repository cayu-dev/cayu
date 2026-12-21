/**
 * Model text (an agent's reply, a model's answer) shown as Markdown, with GitHub's tables,
 * task lists and strikethrough. Model text is untrusted, so raw HTML in it is never run,
 * unsafe link targets are dropped, and images are shown as their description: loading one
 * would send a request wherever the text points, without anyone clicking.
 *
 * It needs no host, so it works on its own, outside `PartsHostProvider`. Its own entry
 * keeps react-markdown out of apps that show only the other parts.
 */
import ReactMarkdown, { type Components } from "react-markdown"
import remarkGfm from "remark-gfm"

const withClass = (own: string, given: string | undefined) => (given ? `${own} ${given}` : own)

const components: Components = {
  p: ({ node: _, ...props }) => <p className="leading-relaxed" {...props} />,
  a: ({ node: _, href, children, ...props }) =>
    href ? (
      <a
        className="text-primary underline underline-offset-4"
        href={href}
        // A fragment (a footnote and its way back) stays in the reply; anything else opens
        // apart from the app.
        target={href.startsWith("#") ? undefined : "_blank"}
        rel={href.startsWith("#") ? undefined : "noopener noreferrer"}
        {...props}
      >
        {children}
      </a>
    ) : (
      <span>{children}</span>
    ),
  img: ({ alt }) => <span className="text-muted-foreground">[{alt || "image"}]</span>,
  // GFM marks a list holding a task item `contains-task-list`; keep the markers beside it.
  ul: ({ node: _, className, ...props }) => (
    <ul className={withClass("list-disc space-y-1 pl-5", className)} {...props} />
  ),
  ol: ({ node: _, className, ...props }) => (
    <ol className={withClass("list-decimal space-y-1 pl-5", className)} {...props} />
  ),
  h1: ({ node: _, children, ...props }) => (
    <h3 className="text-base font-semibold" {...props}>
      {children}
    </h3>
  ),
  h2: ({ node: _, children, ...props }) => (
    <h3 className="text-base font-semibold" {...props}>
      {children}
    </h3>
  ),
  h3: ({ node: _, children, ...props }) => (
    <h4 className="font-semibold" {...props}>
      {children}
    </h4>
  ),
  blockquote: ({ node: _, ...props }) => (
    <blockquote className="border-l-2 border-border pl-3 text-muted-foreground" {...props} />
  ),
  code: ({ node: _, className, ...props }) => (
    <code
      className={
        className
          ? `${className} font-mono text-sm`
          : "rounded bg-muted px-1 py-0.5 font-mono text-sm"
      }
      {...props}
    />
  ),
  pre: ({ node: _, ...props }) => (
    <pre
      className="overflow-x-auto rounded-md bg-muted p-3 font-mono text-sm [&>code]:bg-transparent [&>code]:p-0"
      {...props}
    />
  ),
  table: ({ node: _, ...props }) => (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm" {...props} />
    </div>
  ),
  th: ({ node: _, ...props }) => (
    <th className="border-b border-border px-2 py-1 text-left font-medium" {...props} />
  ),
  td: ({ node: _, ...props }) => <td className="border-b border-border px-2 py-1" {...props} />,
  hr: ({ node: _, ...props }) => <hr className="border-border" {...props} />,
}

/** `text` as Markdown, in a column that may shrink: long words wrap, wide tables and code scroll. */
export function Markdown({ text }: { text: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-2 break-words">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  )
}
