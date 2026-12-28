import {
  AfterViewChecked,
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ComponentRef,
  ElementRef,
  inject,
  Input,
  inputBinding,
  OnDestroy,
  viewChild,
  ViewContainerRef,
} from '@angular/core';
import {GM3_ROOT_CLASS} from 'org_xprof/frontend/app/common/utils/gm3_flag';
import {RackButton} from 'org_xprof/frontend/app/components/rack/button/index';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';

/**
 * A 'Export as CSV' button component.
 */
@Component({
  changeDetection: ChangeDetectionStrategy.Eager,
  standalone: false,
  selector: 'export-as-csv',
  templateUrl: './export_as_csv.ng.html',
  styleUrls: ['./export_as_csv.scss'],
})
export class ExportAsCsv implements AfterViewInit, AfterViewChecked, OnDestroy {
  @Input() tool = '';
  @Input() sessionId = '';
  @Input() host = '';
  @Input() tqx = '';
  @Input() additionalParams: Map<string, string> = new Map();

  dataService: DataServiceV2Interface = inject(DATA_SERVICE_INTERFACE_TOKEN);
  private readonly hostElement = inject<ElementRef<HTMLElement>>(ElementRef);

  /**
   * Hosts the Material 3 RackButton. Angular adds a comment node to the DOM
   * when this query is first read, so read it only while GM3 is active.
   */
  private readonly legacyAnchor = viewChild('legacyButton', {
    read: ViewContainerRef,
  });
  private rackButtonRef?: ComponentRef<RackButton>;
  private legacyEl?: HTMLElement;
  private renderedGm3 = false;
  private readonly handleRackButtonClick = () => {
    this.exportDataAsCSV();
  };

  /** Follows the application shell's active Material 3 root class. */
  get gm3Enabled(): boolean {
    return (
      typeof document !== 'undefined' &&
      document.documentElement.classList.contains(GM3_ROOT_CLASS)
    );
  }

  ngAfterViewInit(): void {
    this.syncButton();
  }

  ngAfterViewChecked(): void {
    this.syncButton();
  }

  ngOnDestroy(): void {
    this.destroyRackButton();
  }

  exportDataAsCSV() {
    this.dataService.exportDataAsCSV(
      this.sessionId,
      this.tool,
      this.host,
      this.tqx,
      this.additionalParams,
    );
  }

  private syncButton(): void {
    const enabled = this.gm3Enabled;
    if (enabled === this.renderedGm3) {
      return;
    }
    this.renderedGm3 = enabled;

    if (enabled) {
      const legacy =
        this.legacyEl ??
        this.hostElement.nativeElement.querySelector<HTMLElement>(
          'div.save-button',
        );
      if (legacy) {
        this.legacyEl = legacy;
      }
      const buttonRef = this.legacyAnchor()?.createComponent(RackButton, {
        bindings: [
          inputBinding('variant', () => 'outlined'),
          inputBinding('size', () => 'compact'),
          inputBinding('leadingIcon', () => 'download'),
          inputBinding('label', () => 'Export as CSV'),
        ],
      });
      if (buttonRef) {
        const buttonHost = buttonRef.location.nativeElement as HTMLElement;
        buttonHost.classList.add('save-button');
        buttonHost.addEventListener('click', this.handleRackButtonClick);
        buttonRef.changeDetectorRef.detectChanges();
        this.rackButtonRef = buttonRef;
      }
      legacy?.remove();
    } else {
      this.destroyRackButton();
      if (this.legacyEl && !this.legacyEl.isConnected) {
        this.hostElement.nativeElement.prepend(this.legacyEl);
      }
    }
  }

  private destroyRackButton(): void {
    if (!this.rackButtonRef) {
      return;
    }
    const buttonHost = this.rackButtonRef.location.nativeElement as HTMLElement;
    buttonHost.removeEventListener('click', this.handleRackButtonClick);
    this.rackButtonRef.destroy();
    this.rackButtonRef = undefined;
  }
}
