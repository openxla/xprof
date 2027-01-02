## Trace Viewer Tool

You can use Trace Viewer to visualize the timeline of events that occurred
during the profiling session. It displays the durations of operations executed
by your model on different parts of the system, such as the host (CPU) and
accelerators (GPUs or TPUs). This enables you to understand how your model
utilizes hardware resources, identify performance bottlenecks, and optimize your
model for faster execution.

### Which viewer am I using?

Open-source XProf starts in the legacy viewer (v1) on your first visit unless
the link selects v2 or enables fast mode. Check the button above the timeline:

*   **Switch to the new frontend (experimental)** means you're in
    [v1](#interacting-with-the-timeline). Click it to try
    [v2](#trace-viewer-v2).
*   **Switch to the old frontend** means you're in [v2](#trace-viewer-v2). Click
    it to return to v1.

The browser remembers your choice. A link with `use_trace_viewer_v2=true` or
`use_trace_viewer_v2=false` overrides that choice.

![Trace Viewer v1 showing TPU tracks](images/trace_viewer.png) *The v1 timeline
has a Find Events box. For the minimap and Search events box, see
[Trace Viewer v2](#trace-viewer-v2).*

### Dark mode (preview)

Dark mode is part of the Material 3 preview, which is off by default. To turn on
both, add `enable_gm3=true&theme=dark` to any XProf URL:

```
http://localhost:8791/?enable_gm3=true&theme=dark
```

*   Use the sun or moon button in the top toolbar to switch between light and
    dark mode. The browser remembers your choice.
*   `theme=dark` has no effect without the Material 3 preview. To keep the
    preview on without the URL parameter, open [Trace Viewer v2](#trace-viewer-v2)
    and press `;` for **Settings**. Under **Feature flags**, turn on **Enable
    Google Material 3 (GM3) Update** and save.
*   The timeline has its own colors. To match a dark page in v2, choose a dark
    theme such as **Dracula** under **Settings** > **Color settings**.

Dark mode is newer than the 2.24.4 release. If you don't see the button, install
a nightly build:

```
$ pip uninstall xprof tensorboard-plugin-profile
$ pip install xprof-nightly
```

### Supported Platforms

Both TPU and GPU are supported.

The Trace Viewer for GPUs groups events on timelines per GPU chip and the
streams within it, while for TPUs, it organizes events on timelines per TPU chip
and core. In either case, Trace Viewer also presents events on timelines
per-thread for the host CPU that the accelerators are connected to.

![Trace Viewer for GPUs](images/trace_viewer_gpu.png)

### Interacting with the Timeline

These controls are for **v1**. For the minimap, view history, and annotations,
see [Trace Viewer v2](#trace-viewer-v2).

*   Navigation: After clicking an event in the timeline, you can use the
    following keyboard shortcuts:
    *   **W:** Zoom in.
    *   **S:** Zoom out.
    *   **A:** Pan left.
    *   **D:** Pan right.
*   Tool selector: A floating tool selector contains tools you can use by
    clicking on corresponding icons, or by using the corresponding keyboard
    shortcuts:
    *   **Selection Tool (1 or !):** Click an event to select it and view its
        details in the Details pane. Select multiple events via ctrl+click to
        see a summary.
    *   **Pan Tool (2 or @):** Drag to move the timeline horizontally or
        vertically.
    *   **Zoom Tool (3 or #):** Drag to zoom into a specific area of the
        timeline.
    *   **Timing Tool (4 or $):** Drag to mark a time interval. The duration of
        the marked interval will be displayed. You can also use the 'm' key to
        mark a selection and determine its total duration.
*   Zoom to selected events (f): Select one or more events and press the 'f' key
    to quickly zoom into that portion of the timeline. This is useful for
    focusing on a specific training step.

![Trace Viewer Tool Selector](images/trace_viewer_tool_selector.png)

When handling a large number of trace events, Trace Viewer works in streaming
mode. This means it loads data on demand as you pan and zoom across the
timeline, similar to how map applications work. If you zoom faster than the data
can load, you might see a low-resolution representation of the data until it
finishes loading.

### Trace Viewer Interface Components

The following examples show the v1 layout:

*   The time axis runs horizontally at the top, showing time relative to the
    start of the trace.
*   Timelines are organized by sections and tracks, with labels located on the
    left vertical axis. Each section represents a processing element (e.g., a
    device node or host threads) and can be expanded or collapsed. Within each
    section are tracks, which are timelines for specific activities.
*   Events are the colored, rectangular blocks on the timeline tracks,
    representing the duration of an operation or a meta-event like a training
    step. The color of the events does not have a specific meaning.
*   The details pane, which appears at the bottom of the timeline when one or
    more events are selected, shows additional information about the selected
    events, such as their name, start time and duration. When an XLA operation
    is selected, you can see links to the op in the
    [Graph Viewer](graph_viewer.md) tool and other information that can be made
    available by the framework and compiler, including pointers to source code
    and/or the Python stack trace, the framework op that caused this XLA op to
    get generated, etc. It may also show FLOPS (number of floating point
    operations executed by the op) and bytes accessed by the op. This
    information is statically acquired from XLA during compilation, rather than
    runtime information from the profile.

    ![Trace Viewer Details pane](images/trace_viewer_details.png)

### Trace Viewer v2

For very large profiles (hundreds of MBs or GBs), you can use Trace Viewer v2
for a smoother experience navigating through millions of events. It uses
WebGPU/Canvas for high-performance rendering.

[Switch to v2](#which-viewer-am-i-using) or set `use_trace_viewer_v2=true` in
the URL. Once the trace loads, click **Take the tour** for tips or press `?` for
keyboard shortcuts.

Trace Viewer v2 needs:

*   A browser that supports WebGPU, such as a recent version of Chrome, with
    hardware acceleration turned on.
*   A page served over HTTPS or from `localhost`. Browsers don't offer WebGPU on
    plain HTTP pages from other hosts, such as `http://my-server:8791`.

If XProf runs on a remote machine,
[forward its port over SSH](capturing_profiles.md#profiling-on-a-remote-machine)
and open it at `http://localhost:8791`, or serve it through an HTTPS proxy. If
v2 still can't start, set `use_trace_viewer_v2=false` to return to v1.

The following screenshots use a synthetic training trace. In this example,
select **Step 3** on the **Training steps** track and press `F`. The minimap
above the timeline shows which part of the trace you're viewing. Drag either
handle to compare Step 3 with its neighbors.

![Trace Viewer v2 with Step 3 selected and the visible time window outlined in the minimap](images/trace_viewer_v2_timeline.png)

#### Find an event and return to your view

*   Press `/` or `Ctrl+F` (`Cmd+F` on macOS) to focus **Search events**. Matches
    can include events outside the visible window. The viewer searches loaded
    data and can request more results for the current host. Press `Enter` for
    the next result or `Shift+Enter` for the previous one. `Esc` clears the
    search; press it again to leave the empty search box.
*   Use the filter bar to choose a **host** or set a time window with
    **start(ms)** and **end(ms)**. In fast mode, the viewer can load the full
    trace and use the time window as the initial view. **Reset to default**
    clears the filters. The viewer uses the hosts specified in the URL or, if
    none are specified, the first available host.
*   The open-source backend doesn't apply the **event**, **event_duration(ms)**,
    **process**, or **thread** filters. To find an event by name, use **Search
    events** instead.
*   Click an event and press `F` to zoom to it. Use the left and right arrow
    keys to select neighboring events. Press `0` to reset the view.
*   Use **Previous view** and **Next view** or `Alt+Left` and `Alt+Right`
    (`Option` on macOS) to revisit time windows without undoing edits. On a
    narrow toolbar, look under **More options**. The viewer remembers up to 50
    views. Pause for half a second to record a view. Scrolling vertically
    updates the position within a view without adding another view.

For example, searching for `MatMul` finds five matches in the sample trace.
Press `Enter` to move between matches. For the third match, **Event details**
shows a start time of 29.5 ms and a duration of 2.65 ms.

![The third MatMul result selected on the Compute track with Event details below](images/trace_viewer_v2_search.png)

#### Navigate and organize tracks

*   Pan with `A` and `D`, and zoom with `W` and `S`. Scroll to move vertically,
    hold `Shift` while scrolling to pan, or hold `Ctrl` (`Cmd` on macOS) while
    scrolling to zoom.
*   In the minimap, drag the highlighted window to pan, drag its edges to zoom,
    or double-click the minimap (or press `0`) to see the whole trace. Open
    annotations and bookmarks appear as top-anchored markers that cluster into a
    numbered badge when dense (hover to preview, click to jump or choose from a
    cluster picker), while your selected event shows a bottom indicator. Minimap
    colors follow your active theme, and focusing the lens enables keyboard
    navigation (`←`/`→`, `Home`/`End`, `+`/`-`, `0`).
*   Choose what dragging does: `1` selects a box of events, `2` pans, `3` zooms
    as you drag vertically, and `4` measures time. The browser remembers your
    last mode. In a box selection summary, click a linked name to jump to a
    single occurrence.
*   Click an expandable label to collapse or expand its track. Right-click to
    copy its name. Drag the divider to resize the label column. Hover over a
    top-level process to pin or hide it. Drag a handle to reorder sibling tracks
    within their section. The browser saves track order and expansion choices,
    but not pins or hidden processes, across reloads.
*   Press `;` for **Settings**. Use **General** for navigation speed and smooth
    motion, **Color settings** for light and dark themes, and **Feature flags**
    to toggle features such as the minimap, bookmarks, HLO dependency arrows, or
    the right side panel.
*   Choosing **Dracula**, **Monokai**, **Solarized Dark**, or **Material** in
    **Color settings** and clicking **Save** switches the timeline and its
    panels to dark mode without reloading the page: the toolbar, minimap,
    canvas, Event details, HLO mini graph, multi-selection table, and
    Annotations.

#### Measure time and keep notes

*   Drag in Measure mode, or hold `Shift` and drag in Pan or Zoom mode. Drag a
    range edge to resize it. `M` toggles a range spanning the selected events;
    without a selection, it clears the marked ranges. Press `B` over a track or
    the ruler to bookmark the time under the pointer.
*   Open **Annotations** on the right to find ranges and bookmarks. Click a
    range or bookmark label to edit its note. Select an event, a box of events
    or a counter sample to write a note about it. With nothing selected, a new
    note captures the current time window. Use **Locate in trace** to return.
*   At 4 or more threads, a search box appears to filter notes, replies, and
    event names. Sort by **Newest** or **Timeline**, undo an accidental resolve
    from the inline **Undo** banner, or click the header download menu to
    **Copy as Markdown** or **Download .md** for sharing in issues and docs.
*   In **Event details**, hover over a flow or property row and click its
    annotation icon. To quote part of an event, highlight text in the JSON tree
    and click **Annotate selection**.
*   Click **×** to remove a range or bookmark. If it has a note or replies, the
    thread moves to **Resolved**. Choose **Reopen** to restore the mark. In the
    panel, resolving or deleting the last open thread on a mark removes that
    mark. **Delete** also removes the thread and its replies.
*   This browser saves annotations for the current run or session. Sharing a
    link doesn't share your notes. The viewer doesn't save annotations for
    traces without a run or session, such as files you upload directly.
*   Turn on **Enable Right Side Panel** to restore open ranges when you reload
    the trace. To restore bookmarks as well, turn on **Enable Bookmarks**.
*   The panel keeps up to 200 threads. It drops old unedited marks first.
*   Ranges, bookmarks and annotations share a history of up to 50 edits,
    separate from view navigation. On macOS, use `Cmd+Z` to undo and
    `Cmd+Shift+Z` to redo. `Cmd+Y` stays with the browser. On other platforms,
    use `Ctrl+Z` to undo and `Ctrl+Shift+Z` or `Ctrl+Y` to redo.

To flag the longer **Get batch** event in Step 3, clear the search and drag
across the event in Measure mode. Click the range label and add a note, such as
`Check input wait`. The note appears both on the timeline and in
**Annotations**.

![A measured range over Get batch with Check input wait on the timeline and in the Annotations panel](images/trace_viewer_v2_annotations.png)

#### Follow related events

Choose categories in **Flow Events**. Click **Incoming flow** or **Outgoing
flow** links in **Event details** to jump to the other end of a connection.

For an XLA operation with graph data, the one-hop graph shows its inputs on the
left and consumers on the right. Click an available neighbor to select its
matching event. The graph recenters on the new selection. A dimmed node has no
matching event in the loaded timeline. To explore farther, open
[Graph Viewer](graph_viewer.md).

On the timeline, teal arrows show inputs and orange arrows show consumers by
default. Up to eight arrows appear on each side. Only loaded events on the same
track can be linked. If an arrow is missing, try zooming in or panning toward
the related event.

### Typical Sections and Tracks

Trace Viewer provides the following sections and tracks.

*   One section for each TPU node, with the following tracks:
    *   **Steps**: Shows the duration of the training steps running on that TPU
        core, if appropriately annotated in the user program or framework.
    *   **XLA Modules**: the XLA program being executed.
    *   **XLA Ops**: Shows the XLA HLO operations that ran on the TPU core. Each
        higher-level framework operation (JAX, Tensorflow, or PyTorch, for
        example) is translated into one or several XLA operations, which are
        then compiled to run on the TPU.
    *   **XLA TraceMe**: User-specified annotations in their code describing
        logical units of work they intend to track. You may still see data here
        even if you didn’t add any annotations; those are typically added by XLA
        (e.g., barrier cores), or XProf itself (e.g., dropped trace entries).
    *   **Framework Name Scope**: For each framework op, a visualization of the
        stack trace. For brevity, this track only appears for a single device.
    *   **Framework Ops**: Displays framework operations (JAX, Tensorflow, or
        PyTorch, for example) executed on the TPU core, if appropriately
        annotated in the user program or framework.
    *   **Framework Name Scope**: For each framework op, a visualization of the
        stack trace. For brevity, this track only appears for a single device.
    *   **Source code**: Path to the source code being executed, if available in
        the profile.
    *   **Scalar unit**: For TPUs, events executing on the scalar unit, depicted
        if present in the profile.
    *   **TensorCore Sync Flags**: Synchronization mechanism on TPUs, depicted
        if present in the profile.
    *   **Host Offload**: Ops that asynchronously move data between host memory
        and accelerator memory. There are typically corresponding start and stop
        ops that appear on the XLA Ops line indicating the accelerator getting
        prepared for the data transfer (e.g., marking source/destination memory
        regions as “in use” for the duration of the transfer). There may be
        multiple host offload rows present if there are multiple offload ops
        executing in parallel, requiring the trace viewer to concurrently
        display multiple events.
    *   **LLO Utilization**: Shows hardware resource utilization for
        [XLA Custom Calls](custom_call_profiling.md), if the corresponding XLA
        flags are enabled.
*   One section for each Sparsecore node: Some TPU generations (e.g.,
    [TPU v5p](https://cloud.google.com/tpu/docs/v5p) and
    [Trillium](https://cloud.google.com/tpu/docs/v6e)) are equipped with one or
    more SparseCore units in addition to the dense compute MXU units; modules,
    ops, and TraceMes associated with these cores will appear in this section.
*   One section for each GPU node, with the following tracks:
    *   One track per stream, with the stream name also including information
        about the types of operations executed on the stream (Memcpy, Compute,
        etc.).
    *   **Launch Stats**: Shows the max and average time spent in the launch
        phase.
    *   **Steps**, **XLA Modules**, **Framework Ops**, **Framework Name Scope**,
        **Source code**: These are all similar to TPU sections.
    *   **XLA TraceMe** is not supported for GPUs.
    *   **XLA Ops** do appear in GPU sections, but these are not currently
        always accurate, since they are derived from the stream data. They
        therefore can’t fully account for the GPU’s execution model where there
        may be an N:M mapping of XLA Ops to the actual kernels that get executed
        on the different streams, and the dynamic scheduling of multiple streams
        onto different SMs in the hardware.
*   One section for each component (e.g., one threadpool) running on the host
    machine's CPU, with one track per thread, in the case of threadpools. This
    is also where you will see Python traces if these were enabled during
    profile collection.

Note that only the XLA Ops for TPUs and stream data for GPUs are directly
grounded in the collected profile; all other lines are “derived lines”,
involving optional “sideband” information provided by the compiler, optional
user annotations, and/or heuristics applied by XProf. Therefore, these derived
lines may or may not appear in certain profiles.

### Other Features

*   In v1, the **Find Events...** search bar searches event names in the visible
    time window. For v2, see
    [Search events](#find-an-event-and-return-to-your-view).

    ![Trace Viewer Find events search bar](images/trace_viewer_find.png)

*   **Flow Events**: Enabling this option by clicking the “Flow Events” button
    in the top bar adds visualizations, linking events in one thread or line to
    events in another thread line. For example, there may be an arrow drawn from
    the op on the host that enqueues or launches work for an accelerator, to the
    op on the accelerator that executes that work. XProf determines these links
    via a combination of user annotations, built-in heuristics, and by
    post-processing information it receives from different components (e.g.,
    CUPTI drivers, kernel launch IDs, TPU runtime information, etc.).

### From Trace Viewer to HLO Graph

When you click on an XLA op in Trace Viewer, you can click the link in the
details pane to view the corresponding op in the [Graph Viewer](graph_viewer.md)
tool. This allows you to understand the context of the op within the HLO graph,
and see how it relates to other ops in the graph.

![Trace Viewer to Graph Viewer](images/trace_viewer_to_hlo_graph_1.png) *In v1,
the details pane links to the selected operation in Graph Viewer. In v2, you can
also [follow related events](#follow-related-events) without leaving the
timeline.*

![Graph Viewer](images/trace_viewer_to_hlo_graph_2.png) *Note the same XLA
operation highlighted in the Graph Viewer, with its connections to other
operations in the HLO graph.*
