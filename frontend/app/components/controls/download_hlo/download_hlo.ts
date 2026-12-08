import {
  ChangeDetectionStrategy,
  Component,
  inject,
  Input,
  OnDestroy,
} from '@angular/core';
import {ActivatedRoute} from '@angular/router';
import {GRAPH_TYPE_DEFAULT} from 'org_xprof/frontend/app/common/constants/constants';
import {FileExtensionType} from 'org_xprof/frontend/app/common/constants/enums';
import {createSessionIdResolver} from 'org_xprof/frontend/app/common/utils/utils';
import {
  DATA_SERVICE_INTERFACE_TOKEN,
  DataServiceV2Interface,
} from 'org_xprof/frontend/app/services/data_service_v2/data_service_v2_interface';
import {combineLatest, of, ReplaySubject} from 'rxjs';
import {takeUntil} from 'rxjs/operators';

import {BlobDownloader} from './blob_downloader';

declare interface DownloadMenuItem {
  text: string;
  value: string;
}

const DOWNLOAD_HLO_PROTO_MENU_ITEMS: DownloadMenuItem[] = [
  {text: 'Download as .pb', value: FileExtensionType.PROTO_BINARY},
  {text: 'Download as .pbtxt', value: FileExtensionType.PROTO_TEXT},
  {text: 'Download as short text', value: FileExtensionType.SHORT_TEXT},
  {text: 'Download as long text', value: FileExtensionType.LONG_TEXT},
];

/** A component to download hlo module in proto, text or json formats. */
@Component({
  changeDetection: ChangeDetectionStrategy.Default,
  standalone: false,
  selector: 'download-hlo',
  templateUrl: './download_hlo.ng.html',
  styleUrls: ['./download_hlo.scss'],
  providers: [BlobDownloader],
})
export class DownloadHlo implements OnDestroy {
  /** The hlo module name. */
  @Input() moduleName: string = '';
  /** Includes metadata in the proto. */
  @Input() showMetadata: boolean = false;
  /** The graph type to download. */
  @Input() graphType: string = GRAPH_TYPE_DEFAULT;

  readonly downloadMenuItems = DOWNLOAD_HLO_PROTO_MENU_ITEMS;
  private readonly destroyed = new ReplaySubject<void>(1);
  private readonly dataService: DataServiceV2Interface = inject(
    DATA_SERVICE_INTERFACE_TOKEN,
  );
  private readonly route = inject(ActivatedRoute);
  private readonly downloader = inject(BlobDownloader);
  sessionId = '';

  constructor() {
    const resolveSessionId = createSessionIdResolver();
    combineLatest([
      this.route.params ?? of({}),
      this.route.queryParams ?? of({}),
    ])
      .pipe(takeUntil(this.destroyed))
      .subscribe(([params, queryParams]) => {
        this.sessionId = resolveSessionId(params, queryParams, this.sessionId);
      });
  }

  get canDownload(): boolean {
    return Boolean(this.sessionId.trim() && this.moduleName?.trim());
  }

  get tooltipText(): string {
    if (!this.sessionId.trim()) {
      return 'Session ID is required to download HloProto';
    }
    if (!this.moduleName?.trim()) {
      return 'Select a module to download HloProto';
    }
    return 'Download HloProto of the selected module';
  }

  downloadHloProto(type: string) {
    if (!this.canDownload) return;
    const sanitizedModuleName =
      this.moduleName
        .trim()
        .replace(/[^A-Za-z0-9._()-]/g, '_')
        .replace(/^[.-]+/, '') || 'hlo_module';
    const fileName = `${sanitizedModuleName}.${type}`;
    this.dataService
      .downloadHloProto(
        this.sessionId,
        this.graphType,
        this.moduleName,
        type,
        this.showMetadata,
      )
      ?.pipe(takeUntil(this.destroyed))
      .subscribe((data) => {
        if (data == null) return;
        if (type === FileExtensionType.PROTO_BINARY) {
          this.downloader.downloadBlob(data as Blob, fileName);
        } else {
          this.downloader.downloadString(data as string, fileName);
        }
      });
  }

  ngOnDestroy() {
    this.destroyed.next();
    this.destroyed.complete();
  }
}
