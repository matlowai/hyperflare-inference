------------------------ MODULE DiffusionLifecycle ------------------------
EXTENDS Naturals, Sequences, FiniteSets

\* Bounded lifecycle model for Helios diffusion scheduling and rank-0 RGB
\* output-buffer ownership across two request slots and a two-frame execution
\* queue. Output-binding D2H readback completes synchronously inside
\* GraphExecutor::poll() before FrameCompletion reaches complete_diffusion.

CONSTANTS MaxSubmissions, MaxGeneration, MaxSteps
VARIABLE state

Slots == {0, 1}
NoSlot == 2
FrameParities == {0, 1}

Free == 0
Live == 1
Retiring == 2

StageNone == 0
StageEncode == 1
StageDenoise == 2
StageDecode == 3

KindEncode == 1
KindDenoise == 2
KindDecode == 3

Members(mask) == CASE mask = 1 -> {0}
                  [] mask = 2 -> {1}
                  [] mask = 3 -> Slots

Initial == [submitted |-> 0,
            completed |-> 0,
            phase |-> [s \in Slots |-> Free],
            generation |-> [s \in Slots |-> 0],
            lastUse |-> [s \in Slots |-> 0],
            stage |-> [s \in Slots |-> StageNone],
            completedSteps |-> [s \in Slots |-> 0],
            scheduledSteps |-> [s \in Slots |-> 0],
            totalSteps |-> [s \in Slots |-> 0],
            frameOwner |-> [p \in FrameParities |-> 0],
            rgbBufOwner |-> NoSlot,
            rgbBufFence |-> 0,
            rgbBufGen |-> 0,
            queue |-> <<>>]

Init == state = Initial

Admit(before, after, slot, steps) ==
    /\ before.phase[slot] = Free
    /\ before.generation[slot] < MaxGeneration
    /\ steps \in 1..MaxSteps
    /\ before.rgbBufOwner # slot
    /\ after = [before EXCEPT !.phase[slot] = Live,
                              !.generation[slot] = @ + 1,
                              !.lastUse[slot] = 0,
                              !.stage[slot] = StageEncode,
                              !.completedSteps[slot] = 0,
                              !.scheduledSteps[slot] = 0,
                              !.totalSteps[slot] = steps]

CommitEncode(before, after, slot) ==
    LET fence == before.submitted + 1
        parity == fence % 2
        pending == [fence |-> fence,
                    kind |-> KindEncode,
                    members |-> {slot},
                    generation |-> [s \in {slot} |-> before.generation[s]],
                    barrier |-> 1,
                    frame |-> parity,
                    stepIndex |-> [s \in {slot} |-> 0],
                    gpuDone |-> FALSE]
    IN /\ before.submitted < MaxSubmissions
       /\ Len(before.queue) = 0
       /\ before.frameOwner[parity] = 0
       /\ before.phase[slot] = Live
       /\ before.stage[slot] = StageEncode
       /\ after = [before EXCEPT !.submitted = fence,
                                 !.lastUse[slot] = fence,
                                 !.frameOwner[parity] = fence,
                                 !.queue = Append(@, pending)]

CommitDenoise(before, after, mask) ==
    LET selected == Members(mask)
        fence == before.submitted + 1
        parity == fence % 2
        reachesFinal == \E s \in selected : before.scheduledSteps[s] + 1 = before.totalSteps[s]
        barrier == IF reachesFinal THEN 1 ELSE 0
        pending == [fence |-> fence,
                    kind |-> KindDenoise,
                    members |-> selected,
                    generation |-> [s \in selected |-> before.generation[s]],
                    barrier |-> barrier,
                    frame |-> parity,
                    stepIndex |-> [s \in selected |-> before.scheduledSteps[s]],
                    gpuDone |-> FALSE]
    IN /\ before.submitted < MaxSubmissions
       /\ Len(before.queue) < 2
       /\ before.frameOwner[parity] = 0
       /\ \A i \in 1..Len(before.queue) : before.queue[i].barrier = 0
       /\ \A s \in selected :
            /\ before.phase[s] = Live
            /\ before.stage[s] = StageDenoise
            /\ before.scheduledSteps[s] < before.totalSteps[s]
       \* Step N-1 sets a trailing barrier and may chain in queue slot 2 only
       \* behind a non-barrier denoise submission.
       /\ barrier = 0 \/ Len(before.queue) = 0
          \/ (\A i \in 1..Len(before.queue) :
                 before.queue[i].kind = KindDenoise /\ before.queue[i].barrier = 0)
       /\ after = [before EXCEPT !.submitted = fence,
                                 !.lastUse = [s \in Slots |->
                                     IF s \in selected THEN fence ELSE before.lastUse[s]],
                                 !.scheduledSteps = [s \in Slots |->
                                     IF s \in selected THEN before.scheduledSteps[s] + 1
                                                       ELSE before.scheduledSteps[s]],
                                 !.frameOwner[parity] = fence,
                                 !.queue = Append(@, pending)]

CommitDecode(before, after, slot) ==
    LET fence == before.submitted + 1
        parity == fence % 2
        pending == [fence |-> fence,
                    kind |-> KindDecode,
                    members |-> {slot},
                    generation |-> [s \in {slot} |-> before.generation[s]],
                    barrier |-> 1,
                    frame |-> parity,
                    stepIndex |-> [s \in {slot} |-> 0],
                    gpuDone |-> FALSE]
    IN /\ before.submitted < MaxSubmissions
       /\ Len(before.queue) = 0
       /\ before.frameOwner[parity] = 0
       /\ before.rgbBufOwner = NoSlot
       /\ before.phase[slot] = Live
       /\ before.stage[slot] = StageDecode
       /\ after = [before EXCEPT !.submitted = fence,
                                 !.lastUse[slot] = fence,
                                 !.frameOwner[parity] = fence,
                                 !.rgbBufOwner = slot,
                                 !.rgbBufFence = fence,
                                 !.rgbBufGen = before.generation[slot],
                                 !.queue = Append(@, pending)]

\* GPU compute stream completes queued graphs in FIFO order. For Decode graphs,
\* output-binding D2H readback completes synchronously before Complete runs.
GpuProduce(before, after) ==
    \E idx \in 1..Len(before.queue) :
        /\ ~before.queue[idx].gpuDone
        /\ \A j \in 1..(idx - 1) : before.queue[j].gpuDone
        /\ LET nextQueue == [before.queue EXCEPT ![idx].gpuDone = TRUE]
           IN after = [before EXCEPT !.queue = nextQueue]

Complete(before, after) ==
    /\ Len(before.queue) > 0
    /\ Head(before.queue).gpuDone
    /\ LET head == Head(before.queue)
           fence == head.fence
           isDecode == head.kind = KindDecode
           nextRgbBufOwner == IF isDecode THEN NoSlot ELSE before.rgbBufOwner
           released == {s \in Slots :
                           \/ (isDecode /\ s \in head.members)
                           \/ (before.phase[s] = Retiring
                               /\ before.lastUse[s] <= fence
                               /\ nextRgbBufOwner # s)}
           nextCompletedSteps == [s \in Slots |->
               IF s \in released THEN 0
               ELSE IF head.kind = KindDenoise /\ s \in head.members
                    THEN before.completedSteps[s] + 1
                    ELSE before.completedSteps[s]]
           nextStage == [s \in Slots |->
               IF s \in released THEN StageNone
               ELSE IF before.phase[s] = Live /\ s \in head.members THEN
                   CASE head.kind = KindEncode -> StageDenoise
                     [] head.kind = KindDenoise ->
                         IF nextCompletedSteps[s] = before.totalSteps[s]
                         THEN StageDecode
                         ELSE StageDenoise
                     [] head.kind = KindDecode -> StageNone
               ELSE before.stage[s]]
       IN after = [before EXCEPT !.completed = fence,
                                 !.queue = Tail(@),
                                 !.frameOwner[head.frame] = 0,
                                 !.rgbBufOwner = nextRgbBufOwner,
                                 !.rgbBufFence = IF isDecode THEN 0 ELSE @,
                                 !.rgbBufGen = IF isDecode THEN 0 ELSE @,
                                 !.phase = [s \in Slots |->
                                     IF s \in released THEN Free ELSE before.phase[s]],
                                 !.lastUse = [s \in Slots |->
                                     IF s \in released THEN 0 ELSE before.lastUse[s]],
                                 !.stage = nextStage,
                                 !.completedSteps = nextCompletedSteps,
                                 !.scheduledSteps = [s \in Slots |->
                                     IF s \in released THEN 0 ELSE before.scheduledSteps[s]],
                                 !.totalSteps = [s \in Slots |->
                                     IF s \in released THEN 0 ELSE before.totalSteps[s]]]

Cancel(before, after, slot) ==
    /\ before.phase[slot] = Live
    /\ LET waiting == before.lastUse[slot] > before.completed
       IN after = [before EXCEPT !.phase[slot] = IF waiting THEN Retiring ELSE Free,
                                 !.lastUse[slot] = IF waiting THEN @ ELSE 0,
                                 !.stage[slot] = IF waiting THEN @ ELSE StageNone,
                                 !.completedSteps[slot] = IF waiting THEN @ ELSE 0,
                                 !.scheduledSteps[slot] = IF waiting THEN @ ELSE 0,
                                 !.totalSteps[slot] = IF waiting THEN @ ELSE 0]

UnconfirmedDrain(before, after) == after = before

ConfirmedDrain(before, after) ==
    after = [before EXCEPT !.completed = before.submitted,
                           !.queue = <<>>,
                           !.frameOwner = [p \in FrameParities |-> 0],
                           !.rgbBufOwner = NoSlot,
                           !.rgbBufFence = 0,
                           !.rgbBufGen = 0,
                           !.phase = [s \in Slots |-> Free],
                           !.lastUse = [s \in Slots |-> 0],
                           !.stage = [s \in Slots |-> StageNone],
                           !.completedSteps = [s \in Slots |-> 0],
                           !.scheduledSteps = [s \in Slots |-> 0],
                           !.totalSteps = [s \in Slots |-> 0]]

Next == (\E s \in Slots, steps \in 1..MaxSteps : Admit(state, state', s, steps))
     \/ (\E s \in Slots : CommitEncode(state, state', s))
     \/ (\E mask \in 1..3 : CommitDenoise(state, state', mask))
     \/ (\E s \in Slots : CommitDecode(state, state', s))
     \/ GpuProduce(state, state')
     \/ Complete(state, state')
     \/ (\E s \in Slots : Cancel(state, state', s))
     \/ UnconfirmedDrain(state, state')
     \/ ConfirmedDrain(state, state')

WellTyped(st) ==
    /\ st.submitted \in 0..MaxSubmissions
    /\ st.completed \in 0..st.submitted
    /\ st.phase \in [Slots -> {Free, Live, Retiring}]
    /\ st.generation \in [Slots -> 0..MaxGeneration]
    /\ \A s \in Slots : st.phase[s] # Free => st.generation[s] >= 1
    /\ st.lastUse \in [Slots -> 0..st.submitted]
    /\ st.stage \in [Slots -> {StageNone, StageEncode, StageDenoise, StageDecode}]
    /\ st.completedSteps \in [Slots -> 0..MaxSteps]
    /\ st.scheduledSteps \in [Slots -> 0..MaxSteps]
    /\ st.totalSteps \in [Slots -> 0..MaxSteps]
    /\ st.frameOwner \in [FrameParities -> 0..st.submitted]
    /\ st.rgbBufOwner \in Slots \cup {NoSlot}
    /\ st.rgbBufFence \in 0..st.submitted
    /\ st.rgbBufGen \in 0..MaxGeneration
    /\ Len(st.queue) <= 2
    /\ \A i \in 1..Len(st.queue) :
        /\ st.queue[i].kind \in {KindEncode, KindDenoise, KindDecode}
        /\ st.queue[i].members \subseteq Slots
        /\ st.queue[i].members # {}
        /\ st.queue[i].barrier \in {0, 1}
        /\ st.queue[i].frame \in FrameParities
        /\ st.queue[i].gpuDone \in BOOLEAN

OrderedCompletionsAt(st) ==
    /\ \A i \in 1..Len(st.queue) :
        /\ st.completed < st.queue[i].fence
        /\ st.queue[i].fence <= st.submitted
    /\ \A i \in 1..(Len(st.queue) - 1) :
        /\ st.queue[i].fence < st.queue[i + 1].fence
        /\ st.queue[i + 1].gpuDone => st.queue[i].gpuDone

QueuedReferencesRetainOwnershipAt(st) ==
    \A i \in 1..Len(st.queue) :
        \A s \in st.queue[i].members :
            /\ st.phase[s] # Free
            /\ st.generation[s] = st.queue[i].generation[s]
            /\ st.lastUse[s] >= st.queue[i].fence

RetirementWaitsForCompletionAt(st) ==
    \A s \in Slots :
        st.phase[s] = Retiring => st.lastUse[s] > st.completed

FeedbackIsExclusiveAt(st) ==
    \A i \in 1..Len(st.queue) :
        st.queue[i].barrier = 1 =>
            /\ i = Len(st.queue)
            /\ (i = 2 => st.queue[1].kind = KindDenoise
                      /\ st.queue[1].barrier = 0
                      /\ st.queue[2].kind = KindDenoise)

FrameParityDisjointAt(st) ==
    /\ \A i \in 1..Len(st.queue) : st.queue[i].frame = st.queue[i].fence % 2
    /\ \A i, j \in 1..Len(st.queue) : i # j => st.queue[i].frame # st.queue[j].frame
    /\ \A p \in FrameParities :
        /\ (st.frameOwner[p] = 0) <=> (~\E i \in 1..Len(st.queue) : st.queue[i].frame = p)
        /\ st.frameOwner[p] # 0 =>
            \E i \in 1..Len(st.queue) : st.queue[i].frame = p /\ st.queue[i].fence = st.frameOwner[p]

RgbBufferExclusiveAt(st) ==
    LET decodeIndices == {i \in 1..Len(st.queue) : st.queue[i].kind = KindDecode}
    IN /\ (st.rgbBufOwner = NoSlot) <=> (decodeIndices = {})
       /\ (st.rgbBufOwner = NoSlot) => (st.rgbBufFence = 0 /\ st.rgbBufGen = 0)
       /\ Cardinality(decodeIndices) <= 1
       /\ \A i \in decodeIndices :
            /\ Len(st.queue) = 1
            /\ st.queue[i].barrier = 1
            /\ st.queue[i].members = {st.rgbBufOwner}
            /\ st.queue[i].fence = st.rgbBufFence
            /\ st.queue[i].generation[st.rgbBufOwner] = st.rgbBufGen

NoSlotReuseBeforeDecodeCompleteAt(st) ==
    st.rgbBufOwner \in Slots =>
        /\ st.phase[st.rgbBufOwner] # Free
        /\ st.generation[st.rgbBufOwner] = st.rgbBufGen
        /\ \A i \in 1..Len(st.queue) :
            st.rgbBufOwner \in st.queue[i].members =>
                /\ st.queue[i].kind = KindDecode
                /\ st.queue[i].fence = st.rgbBufFence

ScheduledStepConsistencyAt(st) ==
    /\ \A s \in Slots :
        /\ st.phase[s] = Free =>
            /\ st.stage[s] = StageNone
            /\ st.completedSteps[s] = 0
            /\ st.scheduledSteps[s] = 0
            /\ st.totalSteps[s] = 0
        /\ st.phase[s] # Free =>
            /\ st.totalSteps[s] \in 1..MaxSteps
            /\ st.completedSteps[s] <= st.scheduledSteps[s]
            /\ st.scheduledSteps[s] <= st.totalSteps[s]
        /\ st.scheduledSteps[s] - st.completedSteps[s] =
            Cardinality({i \in 1..Len(st.queue) :
                            st.queue[i].kind = KindDenoise /\ s \in st.queue[i].members})
        /\ st.phase[s] = Live =>
            /\ (st.stage[s] = StageEncode => st.completedSteps[s] = 0 /\ st.scheduledSteps[s] = 0)
            /\ (st.stage[s] = StageDenoise => st.completedSteps[s] < st.totalSteps[s])
            /\ (st.stage[s] = StageDecode =>
                    st.completedSteps[s] = st.totalSteps[s]
                    /\ st.scheduledSteps[s] = st.totalSteps[s])
    /\ \A i \in 1..Len(st.queue) :
        /\ st.queue[i].kind = KindEncode =>
            /\ Len(st.queue) = 1
            /\ Cardinality(st.queue[i].members) = 1
            /\ st.queue[i].barrier = 1
        /\ st.queue[i].kind = KindDenoise =>
            /\ \A s \in st.queue[i].members :
                /\ st.queue[i].stepIndex[s] =
                    st.completedSteps[s]
                    + Cardinality({j \in 1..(i - 1) :
                                      st.queue[j].kind = KindDenoise
                                      /\ s \in st.queue[j].members})
                /\ st.queue[i].stepIndex[s] < st.totalSteps[s]
            /\ st.queue[i].barrier =
                IF (\E s \in st.queue[i].members : st.queue[i].stepIndex[s] + 1 = st.totalSteps[s])
                THEN 1 ELSE 0

TypeOK == WellTyped(state)
OrderedCompletions == OrderedCompletionsAt(state)
QueuedReferencesRetainOwnership == QueuedReferencesRetainOwnershipAt(state)
RetirementWaitsForCompletion == RetirementWaitsForCompletionAt(state)
FeedbackIsExclusive == FeedbackIsExclusiveAt(state)
FrameParityDisjoint == FrameParityDisjointAt(state)
RgbBufferExclusive == RgbBufferExclusiveAt(state)
NoSlotReuseBeforeDecodeComplete == NoSlotReuseBeforeDecodeCompleteAt(state)
ScheduledStepConsistency == ScheduledStepConsistencyAt(state)

Spec == Init /\ [][Next]_state
=============================================================================
