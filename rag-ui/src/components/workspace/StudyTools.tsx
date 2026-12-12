import { forwardRef, useEffect, useImperativeHandle, useRef, useState, type FormEvent } from 'react'
import {
  BookOpenText,
  Check,
  ChevronLeft,
  ChevronRight,
  Clipboard,
  LoaderCircle,
  RotateCcw,
  Sparkles,
  X,
} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api } from '../../lib/api'
import { useWorkspaceStore } from '../../store/useWorkspaceStore'
import type { StudyQuiz, StudySummary } from '../../types/workspace'

type StudyTool = 'summary' | 'quiz'
type QuizMode = 'mcq' | 'flashcards'

export type StudyToolsHandle = {
  openQuiz: (topic: string) => void
}

export const StudyTools = forwardRef<StudyToolsHandle, { subjectId: string }>(
  function StudyTools({ subjectId }, ref) {
  const accessToken = useWorkspaceStore((state) => state.accessToken)
  const [tool, setTool] = useState<StudyTool | null>(null)
  const [topic, setTopic] = useState('')
  const [quizMode, setQuizMode] = useState<QuizMode>('mcq')
  const [summary, setSummary] = useState<StudySummary | null>(null)
  const [quiz, setQuiz] = useState<StudyQuiz | null>(null)
  const [answers, setAnswers] = useState<Record<number, 'A' | 'B' | 'C' | 'D'>>({})
  const [flippedCards, setFlippedCards] = useState<Set<number>>(new Set())
  const [flashcardIndex, setFlashcardIndex] = useState(0)
  const [isLoading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)
  const dialogRef = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (!tool || !dialog) return
    dialog.showModal()
    return () => {
      if (dialog.open) dialog.close()
    }
  }, [tool])

  const openTool = (nextTool: StudyTool, initialTopic = '') => {
    setTopic(initialTopic)
    setQuizMode('mcq')
    setSummary(null)
    setQuiz(null)
    setAnswers({})
    setFlippedCards(new Set())
    setFlashcardIndex(0)
    setError(null)
    setCopied(false)
    setTool(nextTool)
  }

  const closeTool = () => {
    if (!isLoading) setTool(null)
  }

  const runGeneration = async (
    selectedTool: StudyTool,
    selectedTopic: string,
    selectedQuizMode: QuizMode,
  ) => {
    setError(null)
    setSummary(null)
    setQuiz(null)
    setAnswers({})
    setFlippedCards(new Set())
    setFlashcardIndex(0)
    setLoading(true)
    try {
      if (!accessToken) throw new Error('Please sign in again to use study tools.')
      if (selectedTool === 'summary') {
        setSummary(await api.summarizeSubject(accessToken, subjectId, selectedTopic.trim()))
      } else {
        setQuiz(
          await api.generateStudyQuiz(
            accessToken,
            subjectId,
            selectedTopic.trim() || null,
            selectedQuizMode,
          ),
        )
      }
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Study material could not be generated.')
    } finally {
      setLoading(false)
    }
  }

  useImperativeHandle(ref, () => ({
    openQuiz: (initialTopic) => {
      openTool('quiz', initialTopic)
      void runGeneration('quiz', initialTopic, 'mcq')
    },
  }))

  const generate = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (tool) void runGeneration(tool, topic, quizMode)
  }

  const copySummary = async () => {
    if (!summary) return
    try {
      await navigator.clipboard.writeText(summary.summary)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      setError('Could not copy the summary. Check clipboard permissions and try again.')
    }
  }

  const questionCount = quiz?.mode === 'mcq' ? quiz.questions.length : 0
  const completedAnswers = Object.keys(answers).length
  const correctAnswers = quiz?.mode === 'mcq'
    ? quiz.questions.reduce(
      (score, question, index) => score + (answers[index] === question.answer ? 1 : 0),
      0,
    )
    : 0
  const currentFlashcard = quiz?.mode === 'flashcards'
    ? quiz.flashcards[flashcardIndex]
    : null

  return (
    <>
      <section className="study-tools" aria-label="Study tools">
        <div className="history-label"><span>STUDY TOOLS</span></div>
        <button className="study-tool-button" type="button" onClick={() => openTool('summary')}>
          <BookOpenText size={15} />
          <span>Summarize Chapter / Topic</span>
        </button>
        <button className="study-tool-button" type="button" onClick={() => openTool('quiz')}>
          <Sparkles size={15} />
          <span>Generate Practice Quiz</span>
        </button>
      </section>

      {tool && (
        <dialog
          ref={dialogRef}
          className="study-dialog"
          aria-labelledby="study-dialog-title"
          onCancel={(event) => {
            if (isLoading) event.preventDefault()
            else setTool(null)
          }}
          onClose={() => setTool(null)}
          onClick={(event) => {
            if (event.target === event.currentTarget && !isLoading) setTool(null)
          }}
        >
          <header className="study-dialog-header">
            <div className="study-dialog-heading">
              <span className="study-dialog-icon">{tool === 'summary' ? <BookOpenText size={18} /> : <Sparkles size={18} />}</span>
              <div>
                <span className="study-eyebrow">{tool === 'summary' ? 'REVISION NOTES' : 'ACTIVE RECALL'}</span>
                <h2 id="study-dialog-title">{tool === 'summary' ? 'Summarize Chapter / Topic' : 'Practice Quiz & Flashcards'}</h2>
              </div>
            </div>
            <button className="study-close icon-button" type="button" onClick={closeTool} aria-label="Close study tool" disabled={isLoading}>
              <X size={19} />
            </button>
          </header>

          <form className="study-request" onSubmit={generate}>
            <label htmlFor="study-topic">{tool === 'summary' ? 'Topic or document title' : 'Topic (optional)'}</label>
            <div className="study-input-row">
              <input
                id="study-topic"
                value={topic}
                onChange={(event) => setTopic(event.target.value)}
                placeholder={tool === 'summary' ? 'e.g. Cloud service models' : 'Blank selects random textbook excerpts'}
                maxLength={300}
                required={tool === 'summary'}
              />
              {tool === 'quiz' && (
                <select
                  aria-label="Practice material type"
                  value={quizMode}
                  onChange={(event) => {
                    setQuizMode(event.target.value === 'flashcards' ? 'flashcards' : 'mcq')
                    setQuiz(null)
                    setAnswers({})
                    setFlippedCards(new Set())
                    setFlashcardIndex(0)
                  }}
                >
                  <option value="mcq">5 MCQs</option>
                  <option value="flashcards">5 Flashcards</option>
                </select>
              )}
              <button className="button button-primary study-generate" type="submit" disabled={isLoading || (tool === 'summary' && !topic.trim())}>
                {isLoading ? <LoaderCircle className="study-spinner" size={16} /> : <Sparkles size={15} />}
                {isLoading ? 'Generating' : 'Generate'}
              </button>
            </div>
            {tool === 'quiz' && <p className="study-hint">Questions and cards are grounded only in this subject’s textbook excerpts.</p>}
          </form>

          {error && <p className="study-error" role="alert">{error}</p>}

          {summary && (
            <section className="study-result" aria-label="Generated revision summary">
              <div className="study-result-toolbar">
                <span>{summary.sources.length} textbook {summary.sources.length === 1 ? 'source' : 'sources'}</span>
                <button className="study-copy-button" type="button" onClick={copySummary}>
                  {copied ? <Check size={15} /> : <Clipboard size={15} />}
                  {copied ? 'Copied' : 'Copy Summary'}
                </button>
              </div>
              <div className="study-markdown markdown-content">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{summary.summary}</ReactMarkdown>
              </div>
            </section>
          )}

          {quiz?.mode === 'mcq' && (
            <section className="study-result study-quiz-result" aria-label="Practice questions">
              <div className="study-quiz-progress">
                <span>{completedAnswers} of {questionCount} answered</span>
                {completedAnswers === questionCount && (
                  <strong className="study-final-score">Final score: {correctAnswers} / {questionCount}</strong>
                )}
              </div>
              {quiz.questions.map((question, questionIndex) => (
                <article className="study-question" key={`${questionIndex}-${question.question}`}>
                  <h3><span>{String(questionIndex + 1).padStart(2, '0')}</span>{question.question}</h3>
                  <div className="study-options">
                    {(['A', 'B', 'C', 'D'] as const).map((key) => {
                      const selected = answers[questionIndex] === key
                      const answerClass = answers[questionIndex]
                        ? key === question.answer
                          ? ' correct'
                          : selected
                            ? ' incorrect'
                            : ''
                        : ''
                      return (
                        <button
                          className={`study-option${answerClass}`}
                          type="button"
                          key={key}
                          onClick={() => setAnswers((current) => ({ ...current, [questionIndex]: key }))}
                          aria-pressed={selected}
                        >
                          <span>{key}</span>{question.options[key]}
                        </button>
                      )
                    })}
                  </div>
                  {answers[questionIndex] && (
                    <div className={`study-explanation ${answers[questionIndex] === question.answer ? 'is-correct' : 'is-incorrect'}`}>
                      <strong>{answers[questionIndex] === question.answer ? 'Correct!' : `Not quite — the answer is ${question.answer}.`}</strong>
                      <p>{question.explanation}</p>
                      <small className="study-source">
                        Chunk {question.source.id} · {question.source.title}, p. {question.source.page}
                      </small>
                    </div>
                  )}
                </article>
              ))}
              {completedAnswers === questionCount && (
                <button
                  className="study-retry-button"
                  type="button"
                  onClick={() => setAnswers({})}
                >
                  <RotateCcw size={14} /> Try again
                </button>
              )}
            </section>
          )}

          {quiz?.mode === 'flashcards' && (
            <section className="study-result" aria-label="Interactive flashcards">
              <p className="study-flashcard-hint">Select the card to reveal its definition.</p>
              <div className="study-flashcards">
                {currentFlashcard && (() => {
                  const isFlipped = flippedCards.has(flashcardIndex)
                  return (
                    <button
                      className={`study-flashcard ${isFlipped ? 'flipped' : ''}`}
                      type="button"
                      onClick={() => setFlippedCards((current) => {
                        const next = new Set(current)
                        if (next.has(flashcardIndex)) next.delete(flashcardIndex)
                        else next.add(flashcardIndex)
                        return next
                      })}
                      aria-label={`${isFlipped ? 'Definition' : 'Term'}: ${isFlipped ? currentFlashcard.definition : currentFlashcard.term}. Click to flip.`}
                    >
                      <span>{isFlipped ? 'DEFINITION' : `TERM ${String(flashcardIndex + 1).padStart(2, '0')}`}</span>
                      <strong>{isFlipped ? currentFlashcard.definition : currentFlashcard.term}</strong>
                      <small
                        className="study-source"
                        title={`${currentFlashcard.source.id} · ${currentFlashcard.source.title}, p. ${currentFlashcard.source.page}`}
                      >
                        Source {currentFlashcard.source.id} · {currentFlashcard.source.title}, p. {currentFlashcard.source.page}
                      </small>
                      <small>Click to flip</small>
                    </button>
                  )
                })()}
                <div className="study-flashcard-navigation">
                  <button
                    className="study-retry-button"
                    type="button"
                    onClick={() => setFlashcardIndex((index) => Math.max(0, index - 1))}
                    disabled={flashcardIndex === 0}
                  >
                    <ChevronLeft size={14} /> Previous
                  </button>
                  <span>{flashcardIndex + 1} of {quiz.flashcards.length}</span>
                  <button
                    className="study-retry-button"
                    type="button"
                    onClick={() => setFlashcardIndex((index) => Math.min(quiz.flashcards.length - 1, index + 1))}
                    disabled={flashcardIndex >= quiz.flashcards.length - 1}
                  >
                    Next <ChevronRight size={14} />
                  </button>
                </div>
              </div>
            </section>
          )}
        </dialog>
      )}
    </>
  )
  },
)
