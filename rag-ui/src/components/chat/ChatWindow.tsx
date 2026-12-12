import { useEffect, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import {
  ArrowDown,
  ArrowUp,
  Check,
  ChevronDown,
  Copy,
  Cpu,
  FileText,
  Image,
  LoaderCircle,
  MessageSquare,
  Menu,
  Square,
  Waves,
  Cloud,
  Code2,
  BrainCircuit,
  X,
} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { useWorkspaceStore } from '../../store/useWorkspaceStore'
import type { Message, Source, Subject } from '../../types/workspace'
import { ThemeToggle } from '../ThemeToggle'

const buildSourceSuggestions = (subject: Subject | null): string[] => {
  if (
    !subject
    || !(
      subject.hasIndexedDocuments
      || (subject.chunkCount ?? 0) > 0
      || (subject.documentCount ?? 0) > 0
    )
  ) return []

  const topics = [...new Set([
    ...(subject.indexedHeadings ?? []),
    ...(subject.indexedDocumentTitles ?? []),
  ].map((topic) => topic.trim()).filter(Boolean))]
  if (topics.length === 0) {
    return [
      'What are the key ideas in my indexed study sources?',
      'Summarize the main points covered in my study sources.',
      'What should I remember from my uploaded study sources?',
    ]
  }

  return [
    `What does "${topics[0]}" explain?`,
    `Summarize the key ideas in "${topics[1] ?? topics[0]}".`,
    `What should I remember about "${topics[2] ?? topics[0]}"?`,
  ]
}

const cleanHeading = (heading?: string) =>
  heading?.replace(/^\s{0,3}#{1,6}\s*/, '').replace(/\s+#+\s*$/, '').trim() ?? ''

const sourceHeading = (source: Source) =>
  cleanHeading(source.heading) || source.title?.trim() || source.id || 'Retrieved source'

const normalizeQuestion = (question: string) =>
  question.toLocaleLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()

const buildFollowUpSuggestions = (
  subject: Subject | null,
  messages: Message[],
  starterSuggestions: string[],
): string[] => {
  const latestAnswer = [...messages]
    .reverse()
    .find((message) => message.sender === 'assistant' && !message.isStreaming && message.content.trim())
  if (!latestAnswer) return []

  const topics: string[] = []
  const addTopic = (value?: string) => {
    const topic = cleanHeading(value)
    if (topic && !topics.some((existing) => normalizeQuestion(existing) === normalizeQuestion(topic))) {
      topics.push(topic)
    }
  }

  for (const source of latestAnswer.sources) {
    addTopic(source.heading)
    const excerpt = source.excerpt ?? source.snippet ?? ''
    for (const line of excerpt.split(/\r?\n/)) {
      addTopic(line.match(/^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$/)?.[1])
    }
  }
  for (const line of latestAnswer.content.split(/\r?\n/)) {
    addTopic(line.match(/^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$/)?.[1])
  }
  if (topics.length === 0) {
    for (const source of latestAnswer.sources) addTopic(source.title)
  }
  if (topics.length === 0) {
    for (const topic of [...(subject?.indexedHeadings ?? []), ...(subject?.indexedDocumentTitles ?? [])]) {
      addTopic(topic)
    }
  }
  if (topics.length === 0) return []

  const candidates = [
    ...(topics.length > 1 ? [`How are "${topics[0]}" and "${topics[1]}" related?`] : []),
    ...topics.map((topic) => `What evidence in the source supports "${topic}"?`),
    ...topics.map((topic) => `What details about "${topic}" should I remember?`),
  ]
  const excludedQuestions = new Set([
    ...starterSuggestions,
    ...messages.filter((message) => message.sender === 'user').map((message) => message.content),
  ].map(normalizeQuestion))
  const seen = new Set<string>()
  return candidates.filter((candidate) => {
    const normalized = normalizeQuestion(candidate)
    if (!normalized || excludedQuestions.has(normalized) || seen.has(normalized)) return false
    seen.add(normalized)
    return true
  }).slice(0, 2)
}

const subjectIconMap: Record<string, typeof Cpu> = {
  'embedded-system': Cpu,
  'cloud-technology': Cloud,
  'digital-image-processing': Image,
  'digital-signal-processing': Waves,
  'software-engineering': Code2,
}

function SourceAccordion({ message }: { message: Message }) {
  const [isOpen, setIsOpen] = useState(false)
  const [previewSource, setPreviewSource] = useState<Source | null>(null)

  useEffect(() => {
    if (!previewSource) return
    const closeOnEscape = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape') setPreviewSource(null)
    }
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [previewSource])

  if (!message.sources.length) return null

  return (
    <>
      <div className="sources">
        <button className="sources-toggle" onClick={() => setIsOpen((open) => !open)} aria-expanded={isOpen}>
          <span className="sources-toggle-icon"><FileText size={14} /></span>
          <span>Retrieved sources <b>{message.sources.length}</b></span>
          <ChevronDown className={isOpen ? 'chevron-open' : ''} size={15} />
        </button>
        {isOpen && (
          <div className="sources-list">
            {message.sources.map((source, index) => {
              const heading = sourceHeading(source)
              const metadata = [
                source.title?.trim(),
                source.page != null ? `Page ${source.page}` : null,
              ].filter(Boolean).join(' · ')
              return (
                <button
                  className="source-row"
                  key={source.id ?? `${source.title ?? 'source'}-${source.page ?? index}-${index}`}
                  type="button"
                  onClick={() => setPreviewSource(source)}
                  aria-label={`Preview ${heading}${source.page != null ? `, page ${source.page}` : ''}`}
                >
                  <span className="source-file-icon"><FileText size={15} /></span>
                  <span className="source-info">
                    <strong>{heading}</strong>
                    {metadata && <span>{metadata}</span>}
                  </span>
                  {source.score != null && <span className="source-score">{Math.round(source.score * 100)}%</span>}
                </button>
              )
            })}
          </div>
        )}
      </div>
      {previewSource && (
        <div
          className="source-preview-backdrop"
          onClick={(event) => {
            if (event.target === event.currentTarget) setPreviewSource(null)
          }}
        >
          <section
            className="source-preview-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="source-preview-heading"
          >
            <header className="source-preview-header">
              <span>Source preview</span>
              <button type="button" onClick={() => setPreviewSource(null)} aria-label="Close source preview">
                <X size={17} />
              </button>
            </header>
            <p className="source-preview-title">{previewSource.title || previewSource.id || 'Retrieved source'}</p>
            <h2 id="source-preview-heading">{sourceHeading(previewSource)}</h2>
            <div className="source-preview-meta">
              {previewSource.page != null && <span>Page {previewSource.page}</span>}
              {previewSource.score != null && <span>Relevance {Math.round(previewSource.score * 100)}%</span>}
            </div>
            <div className="source-preview-snippet">
              {previewSource.excerpt ?? previewSource.snippet ?? 'No excerpt available.'}
            </div>
          </section>
        </div>
      )}
    </>
  )
}

function ChatMessage({ message }: { message: Message }) {
  const [copied, setCopied] = useState(false)
  const isUser = message.sender === 'user'

  const copyMessage = async () => {
    await navigator.clipboard.writeText(message.content)
    setCopied(true)
    window.setTimeout(() => setCopied(false), 1600)
  }

  return (
    <article className={`message-row ${isUser ? 'message-user' : 'message-assistant'}`}>
      {!isUser && <div className="assistant-avatar"><BrainCircuit size={15} /></div>}
      <div className="message-content-wrap">
        {!isUser && <div className="message-author">Folio <span>·</span> Assistant</div>}
        <div className={`message-bubble ${isUser ? 'user-bubble' : 'assistant-bubble'}`}>
          {message.content ? (
            <div className="markdown-content">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  a: ({ children, ...props }) => <a {...props} target="_blank" rel="noreferrer">{children}</a>,
                  code: ({ children, className, ...props }) => {
                    const inline = !className
                    return inline
                      ? <code className="inline-code" {...props}>{children}</code>
                      : <code className={className} {...props}>{children}</code>
                  },
                }}
              >
                {message.content}
              </ReactMarkdown>
            </div>
          ) : (
            <div className="typing-indicator" aria-label="Assistant is thinking"><span /><span /><span /></div>
          )}
          {message.isStreaming && message.content.length > 0 && <span className="stream-cursor" />}
        </div>
        {!isUser && message.content && (
          <div className="message-actions">
            <button onClick={copyMessage} aria-label="Copy response" title="Copy response">
              {copied ? <Check size={14} /> : <Copy size={14} />}
            </button>
          </div>
        )}
        {!isUser && <SourceAccordion message={message} />}
      </div>
    </article>
  )
}

export function ChatWindow({
  onOpenSidebar,
  onOpenQuiz,
}: {
  onOpenSidebar: () => void
  onOpenQuiz: (topic: string) => void
}) {
  const activeSubject = useWorkspaceStore((state) => state.activeSubject)
  const activeSessionId = useWorkspaceStore((state) => state.activeSessionId)
  const sessions = useWorkspaceStore((state) => state.sessions)
  const messages = useWorkspaceStore((state) => state.messages)
  const isStreaming = useWorkspaceStore((state) => state.isStreaming)
  const isSending = useWorkspaceStore((state) => state.isSending)
  const isLoading = useWorkspaceStore((state) => state.isLoading)
  const error = useWorkspaceStore((state) => state.error)
  const sendMessage = useWorkspaceStore((state) => state.sendMessage)
  const stopGeneration = useWorkspaceStore((state) => state.stopGeneration)
  const [input, setInput] = useState('')
  const [showScrollButton, setShowScrollButton] = useState(false)
  const scrollContainerRef = useRef<HTMLDivElement>(null)
  const isAtBottomRef = useRef(true)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const activeSession = sessions.find((session) => session.id === activeSessionId)
  const suggestions = buildSourceSuggestions(activeSubject)
  const followUpSuggestions = buildFollowUpSuggestions(activeSubject, messages, suggestions)
  const SubjectIcon = activeSubject ? subjectIconMap[activeSubject.slug] : Cpu

  useLayoutEffect(() => {
    isAtBottomRef.current = true
    const container = scrollContainerRef.current
    if (container) container.scrollTop = container.scrollHeight
  }, [activeSessionId])

  useLayoutEffect(() => {
    const container = scrollContainerRef.current
    if (!container || !isAtBottomRef.current) return
    container.scrollTo({
      top: container.scrollHeight,
      behavior: isStreaming ? 'auto' : 'smooth',
    })
  }, [messages, isStreaming])

  if (!activeSubject) return null

  const submit = async (event?: FormEvent<HTMLFormElement>) => {
    event?.preventDefault()
    if (!input.trim() || isStreaming || isSending || isLoading) return
    const quizCommand = /^\/quizz?(?:\s+([\s\S]*))?$/i.exec(input.trim())
    if (quizCommand) {
      onOpenQuiz((quizCommand[1] ?? '').trim())
      setInput('')
      if (textareaRef.current) textareaRef.current.style.height = 'auto'
      return
    }
    if (await sendMessage(input)) {
      setInput('')
      if (textareaRef.current) textareaRef.current.style.height = 'auto'
    }
  }

  const onInputKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      submit()
    }
  }

  const onInputChange = (value: string) => {
    setInput(value)
    const textarea = textareaRef.current
    if (textarea) {
      textarea.style.height = 'auto'
      textarea.style.height = `${Math.min(textarea.scrollHeight, 160)}px`
    }
  }

  const onScroll = () => {
    const container = scrollContainerRef.current
    if (!container) return
    const distanceFromBottom = container.scrollHeight - container.scrollTop - container.clientHeight
    isAtBottomRef.current = distanceFromBottom <= 48
    setShowScrollButton(distanceFromBottom > 240)
  }

  return (
    <section className="chat-panel">
      <header className="chat-header">
        <button
          className="mobile-menu-button icon-button"
          type="button"
          onClick={onOpenSidebar}
          aria-label="Open navigation menu"
        >
          <Menu size={19} />
        </button>
        <div className="chat-header-subject">
          <div className="header-subject-icon"><SubjectIcon size={17} /></div>
          <span>{activeSubject.name}</span>
          <span className="header-divider">/</span>
          <span className="chat-title">{activeSession?.title ?? 'New conversation'}</span>
        </div>
        <div className="chat-header-actions">
          <div className="rag-status"><span>Saved to workspace</span></div>
          <ThemeToggle />
        </div>
      </header>

      <div className="messages-scroll" ref={scrollContainerRef} onScroll={onScroll}>
        {messages.length === 0 ? (
          <div className="chat-welcome">
            <div className="welcome-orbit">
              <div className="welcome-orbit-inner"><SubjectIcon size={29} strokeWidth={1.5} /></div>
              <span className="orbit-dot orbit-dot-one" /><span className="orbit-dot orbit-dot-two" />
            </div>
            <div className="welcome-kicker"><span /> YOUR {activeSubject.name.toUpperCase()} WORKSPACE</div>
            <h1>Let’s make sense<br />of <span>something.</span></h1>
            <p>Start a conversation. Your messages are securely saved to your account.</p>
            <div className="suggestion-area">
              {suggestions.length > 0 ? (
                <>
                  <span className="suggestion-label">A FEW PLACES TO START</span>
                  <div className="suggestion-grid">
                    {suggestions.map((suggestion, index) => (
                      <button
                        className="suggestion-card"
                        key={suggestion}
                        onClick={() => {
                          void sendMessage(suggestion)
                        }}
                      >
                        <span>0{index + 1}</span>{suggestion}<ArrowUp size={14} className="suggestion-arrow" />
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <span className="suggestion-label">Upload and index study sources to get relevant prompts.</span>
              )}
            </div>
          </div>
        ) : (
          <div className="message-list">
            {messages.map((message) => <ChatMessage key={message.id} message={message} />)}
          </div>
        )}
      </div>

      {showScrollButton && (
        <button className="scroll-bottom" onClick={() => scrollContainerRef.current?.scrollTo({ top: scrollContainerRef.current.scrollHeight, behavior: 'smooth' })} aria-label="Scroll to latest message">
          <ArrowDown size={17} />
        </button>
      )}

      {error && <p className="api-error chat-api-error" role="alert">{error}</p>}
      <footer className={`composer-area ${messages.length === 0 ? 'composer-welcome' : ''}`}>
        {messages.length > 0 && (
          suggestions.length === 0 ? (
            <div className="composer-suggestions">
              <BrainCircuit size={15} />
              <span>Upload and index study sources for relevant suggestions.</span>
            </div>
          ) : followUpSuggestions.length > 0 ? (
            <div className="composer-suggestions">
              <BrainCircuit size={15} />
              {followUpSuggestions.map((suggestion) => (
                <button key={suggestion} disabled={isStreaming || isSending || isLoading} onClick={() => setInput(suggestion)}>{suggestion}</button>
              ))}
            </div>
          ) : null
        )}
        <form className="composer" onSubmit={submit}>
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(event) => onInputChange(event.target.value)}
            onKeyDown={onInputKeyDown}
            placeholder={`Ask anything about ${activeSubject.name.toLowerCase()}...`}
            rows={1}
            aria-label="Message"
            disabled={isStreaming || isSending || isLoading}
          />
          <div className="composer-bottom">
            <div className="composer-hint"><span className="hint-icon"><MessageSquare size={13} /></span> Messages are saved to your account</div>
            {isStreaming ? (
              <button className="send-button stop-button" type="button" onClick={stopGeneration} aria-label="Stop generating" title="Stop generating"><Square size={13} fill="currentColor" /></button>
            ) : (
              <button className="send-button" type="submit" disabled={!input.trim() || isSending || isLoading} aria-label="Send message">
                {isSending ? <LoaderCircle size={16} className="loading-spinner" /> : <ArrowUp size={17} />}
              </button>
            )}
          </div>
        </form>
        <p className="composer-disclaimer">Responses use local Ollama models and your subject sources.</p>
      </footer>
    </section>
  )
}
